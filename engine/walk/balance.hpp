
#pragma once
#include "weights.hpp"
#include <eigen3/Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace go2_balance {
using Vec = Eigen::Vector3d;
using Feet = std::array<Vec,4>;
using Values = std::vector<float>;
inline double clamp(double x,double a,double b){ return std::clamp(x,a,b); }
inline Vec read3(const Values& z,int i){ return {z[i],z[i+1],z[i+2]}; }

struct Geometry {
    Feet feet, thigh, knee, axis;
    explicit Geometry(const Values& z) {
        for(int i=0;i<4;++i) {
            const int j=198+3*i;
            double side=(i%2==0)?1.:-1.;
            double hip=side*.1+z[j], upper=(i<2?.8:1.)+z[j+1], lower=-1.5+z[j+2];
            Eigen::AngleAxisd rx(hip,Vec::UnitX()), ry(upper,Vec::UnitY()), rz(lower,Vec::UnitY());
            Vec root((i<2?1.:-1.)*.1934,side*.0465,0.);
            thigh[i]=root+rx*Vec(0.,side*.0955,0.);
            knee[i]=thigh[i]+rx*(ry*Vec(0.,0.,-.213));
            feet[i]=knee[i]+rx*(ry*(rz*Vec(-.002,0.,-.213)));
            axis[i]=rx*Vec::UnitY();
        }
    }
};

class Balance {
    static constexpr double dt=.02, deg=57.29577951308232;
    static constexpr double inf=std::numeric_limits<double>::infinity();
    double early_gain,late_gain;
    double age=10., prev=0., requested=0., heading=0., error=0., gain=0.;
    double carry_idle=inf, displacement=0., forward_displacement=0.;
    double previous_turn=0., integral=0., release_age=inf, attenuation=0.;
    std::deque<double> pitch,offsets=std::deque<double>(10,0.);
    std::deque<Vec> commands;
    std::array<double,4> yaw_weights{};
    std::optional<Feet> odom_feet,support_feet;
    int idle=0, restart_age=100, early_tick=30, late_tick=30, delay=0;
    bool late_enabled=false;
    bool seen_move=false, use_hind=false;

    static Feet implied_velocity(const Feet& feet,const Feet& last,const Vec& gyro){
        Feet v;
        for(int i=0;i<4;++i) v[i]=-(feet[i]-last[i])/dt-gyro.cross((feet[i]+last[i])*.5);
        return v;
    }
    double pitch_deg() const {
        if(pitch.empty())return 0.;
        double mean=std::accumulate(pitch.begin(),pitch.end(),0.)/pitch.size();
        return deg*std::asin(clamp(mean,-1.,1.));
    }
    double lateral_gain() const {
        double p=pitch_deg();
        double base=age<=6.2?gain:clamp((p-8.)/12.,0.,1.);
        double g=std::min(1.,3.*std::max(base,clamp((-p-8.)/12.,0.,1.)));
        if(p < -8.)return g*1.2233042726912675;
        if(p <= 8.)return g;
        double blend=clamp((age-.7)/1.2,0.,1.);
        return g*((1.-blend)*early_gain+blend*late_gain);
    }
    double lateral_offset(const Values& z,const Geometry& g,const Vec& up,const Vec& gyro){
        if(!odom_feet)forward_displacement=0.;
        if(std::abs(z[89])>.001 || age>=9. || z[87]<=0 || std::abs(z[88])>.001){
            odom_feet.reset(); displacement=0.; return 0.;
        }
        if(std::abs(requested)<=.001)return 0.;
        auto last=odom_feet;
        odom_feet=g.feet;
        if(!last)return 0.;
        Feet v=implied_velocity(g.feet,*last,gyro);
        Vec side=up.cross(Vec::UnitX()); side/=std::max(1.e-9,side.norm());
        Vec along=side.cross(up);
        double best=inf,forward=0.,left=0.;
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){
            Vec diff=v[i]-v[j];
            double measure=std::pow(diff.dot(along),2)+std::pow(diff.dot(side),2);
            if(measure<best){best=measure;Vec mean=(v[i]+v[j])*.5;forward=mean.dot(along);left=mean.dot(side);}
        }
        double a=heading-requested;
        displacement+=dt*(forward*std::sin(a)+left*std::cos(a));
        forward_displacement+=dt*(forward*std::cos(a)-left*std::sin(a));
        double ref=requested*(requested>0.?.33730274111590286:.8);
        double dist=displacement*std::cos(ref)-forward_displacement*std::sin(ref);
        return -lateral_gain()*std::copysign(std::min(.035,1.5*std::max(0.,std::abs(dist)-.005)),dist);
    }
    static bool select_hind(const Values& z,int idle_ticks){
        std::vector<double> x{idle_ticks*dt};
        for(auto range: {std::pair<int,int>{87,3},{57,3},{27,3},{198,12},{318,12}})
            x.insert(x.end(),z.begin()+range.first,z.begin()+range.first+range.second);
        for(int i=0;i<12;++i)x.push_back(.25f*z[438+i]-z[198+i]);
        for(auto term: {std::array<int,3>{198,90,12},{57,30,3},{87,60,3}})
            for(int i=0;i<term[2];++i)x.push_back(z[term[0]+i]-z[term[1]+i]);
        namespace w=balance_weights;
        double score=w::weights[0];
        for(int i=0;i<64;++i){
            x[i]=clamp((x[i]-w::center[i])/w::scale[i],-4.,4.);
            score+=x[i]*w::weights[i+1];
        }
        for(int k=0;k<128;++k){
            double arg=w::offset[k];
            for(int i=0;i<64;++i)arg+=x[i]*w::freq[i*128+k];
            score+=std::cos(arg)*w::weights[65+k];
        }
        return score>w::threshold[0];
    }
    void restart(const Values& z,Values& out){
        bool moving=std::abs(z[87])>.02 || std::abs(z[88])>.02;
        if(seen_move && idle>=100 && z[87]>.02 && z[57]<-.1392){
            restart_age=0;use_hind=select_hind(z,idle);
            early_tick=late_tick=0; delay=15;late_enabled=false;
        } else if(delay && z[87]<=.02){
            delay=0;late_tick=30;
        } else if(delay && --delay==0){
            late_tick=0;late_enabled=true;
        }
        if(moving){seen_move=true;idle=0;}else {idle=std::min(idle+1,1000000000); early_tick=late_tick=30;}
        if(z[87]<=.02)restart_age=100;
        if(early_tick>=30 && late_tick>=30 && restart_age>=45)return;
        double state[44]={1.}; int n=1;
        for(int k:{57,27})for(int i=0;i<3;++i)state[n++]=z[k+i];
        state[n++]=z[89];
        for(int k:{198,318})for(int i=0;i<12;++i)state[n++]=z[k+i];
        for(int i=0;i<12;++i)state[n++]=.25f*z[438+i]-z[198+i];
        for(int j=3;j<12;++j){
            bool late=use_hind && restart_age<45 && j>=6; int tick=late?late_tick:early_tick;
            if(late && !late_enabled)continue;
            if(tick<0 || tick>=30)continue;
            const double* w=late?balance_weights::late:balance_weights::early;
            double delta=0.;
            for(int i=0;i<44;++i)delta+=state[i]*w[((tick/6)*44+i)*9+j-3];
            out[j]+=clamp(delta,-.8,.8)*std::min({1.,(tick+1)/3.,(30-tick)/3.});
        }
        restart_age=std::min(100,restart_age+1); early_tick=std::min(30,early_tick+1);late_tick=std::min(30,late_tick+1);
    }
    void support(const Values& z,const Geometry& g,const Vec& up,const Vec& gyro,Values& a){
        double p=0.;for(int i=30;i<60;i+=3)p+=z[i];
        double gate=clamp((p/10.-.07)/.16,0.,1.);
        double env=clamp(std::min((release_age+.02)/.10,(6.972241986998172-release_age)/.10),0.,1.);
        release_age+=dt;
        if(gate==0. || z[87]<=0.){support_feet.reset();return;}
        auto last=support_feet; support_feet=g.feet;
        if(!last)return;
        Feet v=implied_velocity(g.feet,*last,gyro);std::array<double,4> share{};
        double total=0.;
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){
            double vote=1./(.015+(v[i]-v[j]).squaredNorm());
            total+=2*vote;share[i]+=vote;share[j]+=vote;
        }
        Vec avg=Vec::Zero();
        for(int i=0;i<4;++i){share[i]/=total;avg+=share[i]*v[i];}
        double sink=clamp(-avg.dot(up),0.,.5);
        for(int i=0;i<4;++i){
            int group=i>=2;
            double k=(balance_weights::support[group]+balance_weights::support[2+group]*clamp(gyro.y(),-2.,2.))*(1.-attenuation*env);
            double f=gate*share[i]*clamp(k*sink,-30.,30.);
            for(int j=1;j<=2;++j){
                Vec joint=j==1?g.thigh[i]:g.knee[i];
                double torque=-up.dot(g.axis[i].cross(g.feet[i]-joint))*f;
                a[3*i+j]+=static_cast<float>(clamp(torque,-3.,3.)/6.25);
            }
        }
    }
public:
    Balance(double early=.458388569152569,double late=.16336120694228945):early_gain(early),late_gain(late){std::copy_n(balance_weights::yaw,4,yaw_weights.begin());}
    template<class Infer> Values step(const Values& z,Infer&& infer){
        if(z.size()!=450)throw std::invalid_argument("turn balance needs 450 observations");
        double u=z[89];bool on=std::abs(u)>.001,onset=on && std::abs(prev)<=.001;
        bool carry=onset && carry_idle+dt<=6.2; carry_idle=on?0.:carry_idle+dt;
        if(on){if(u*previous_turn<=0.)integral=0.;integral+=u*dt;release_age=inf;}
        else if(previous_turn && std::abs(integral)>.002){
            attenuation=integral>0.?0.:.8278870802558473;release_age=0.;integral=0.;
        }
        previous_turn=on?u:0.;
        Geometry g(z);
        Vec gravity=-read3(z,57),gyro=4.*read3(z,27);
        double yaw_rate=(gravity.y()*gyro.y()+gravity.z()*gyro.z())/std::max(.25,gravity.y()*gravity.y()+gravity.z()*gravity.z());
        Vec up=gravity/std::max(1.e-9,gravity.norm());
        if(onset && !carry)heading=0.;
        else if(on || age<=9.)heading+=dt*yaw_rate;
        offsets.pop_front();offsets.push_back(lateral_offset(z,g,up,gyro));
        Values obs=z;
        for(int i=0;i<10;++i)obs[61+3*i]+=offsets[i];
        if(pitch.size()==25)pitch.pop_front();
        pitch.push_back(z[57]);
        if(on || age<6.2){
            gain=clamp((pitch_deg()-8.)/12.,0.,1.);
            for(int j=0;j<4;++j)yaw_weights[j]=balance_weights::yaw[j]*gain;
        }
        if(onset){error=0.;if(!carry)requested=0.;}
        age=on?0.:age+dt;
        double adjust=0.;
        if(age<=6.2){
            error=clamp(error+dt*(u-yaw_rate),-.55,.55);
            requested=clamp(requested+dt*u,-.55,.55);
            double moving=clamp(std::abs(z[87])/.08,0.,1.);
            adjust=clamp(yaw_weights[0]*u+yaw_weights[1]*error*(1.-moving)+yaw_weights[2]*error*moving+yaw_weights[3]*requested*moving*(!on),-.4,.4);
        }
        prev=u;
        if(commands.empty())for(int i=0;i<9;++i)commands.push_back(read3(obs,60+3*i));
        if(commands.size()==10)commands.pop_front();
        Vec line=read3(obs,87);line.z()+=adjust;commands.push_back(line);
        if(std::any_of(yaw_weights.begin(),yaw_weights.end(),[](double w){return w!=0.;}))
            for(int i=0;i<10;++i)for(int j=0;j<3;++j)obs[60+3*i+j]=commands[i][j];
        #ifdef GO2_SCRATCH_SPEED
        for(int i=0;i<10;++i)for(int k=0;k<2;++k){
            float &v=obs[60+3*i+k];
            double raw=k==0?2.*v:v;
            double window=std::max(0.,1.-std::abs(std::abs(raw)-.08)/.08);
            if(raw!=0.)v+=static_cast<float>((k==0?.5:1.)*std::copysign(1.,raw)*balance_weights::slow[k]*window);
        }
#endif
        Values out=infer(obs);
        if(out.size()!=12)throw std::runtime_error("invalid base-network action size");
        support(z,g,up,gyro,out);
        restart(z,out);
        return out;
    }
};
} 
