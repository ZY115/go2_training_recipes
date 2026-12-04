#include "balance.hpp"
#include <memory>
using go2_balance::Balance;
using go2_balance::Values;
using Callback = int (*)(const float*,float*);
extern "C" {
void* make_balance(double early,double late) {
    return new Balance(early,late);
}
void drop_balance(void* ptr) {
    delete static_cast<Balance*>(ptr);
}
int step_balance(void* ptr,const float* history,float* output,Callback infer) {
    try {
        auto action=static_cast<Balance*>(ptr)->step(Values(history,history+450),[&](const Values& x){
            Values result(12);
            if(infer(x.data(),result.data())!=0)throw std::runtime_error("ONNX inference failed");
            return result;
        });
        std::copy_n(action.data(),12,output);
        return 0;
    } catch(...) {
        return -1;
    }
}
}
