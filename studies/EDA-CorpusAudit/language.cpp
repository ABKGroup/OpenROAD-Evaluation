// Fixed interpolated token predictor. Count document-final contexts separately
// so each conditional distribution normalizes over next tokens, without EOS.
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cassert>
#include <cstring>

using Word=uint32_t;
using Wide=uint64_t;
constexpr Wide Base=UINT64_C(0x9e3779b185ebca87);
constexpr int MaxN=5;
constexpr Word Vocab=200019;
constexpr double Prior=0.1;
constexpr double Smooth=16.0;
struct Count{Word pos=0, count=0,terminal=0;};
struct NGram{
    std::vector<Count> table;
    Word mask;
    explicit NGram(Word n):table(n),mask(n-1){}
    template<bool write>
    Count* index(const Word* corpus,const Word* q,Wide h,int k,Word last){
        Word slot=k==1?*q:((h^(h>>32))&mask);
        for(;;){
            Count& t=table[slot];
            if(!t.count){
                if(!write)return nullptr;
                t.pos=last+1-k;
                return &t;
            }
            if(k==1||!std::memcmp(q,corpus+t.pos,k*sizeof(Word)))return &t;
            slot=(slot+1)&mask;
        }
    }
};
struct Predictor{
    const Word *corpus;
    Word n;
    std::vector<NGram> grams;
    Predictor(const Word* src,Word n,const Word* lengths,Word docs):corpus(src),n(n){
        Word size=1;
        while(size*0.70<n)size*=2;
        grams.reserve(MaxN);
        grams.emplace_back(Vocab);
        for(int i=1;i<MaxN;i++)grams.emplace_back(size);
        Word off=0;
        for(Word i=0;i<docs;i++){
            Word end=off+lengths[i];
            for(Word j=off;j<end;j++){
                assert(src[j]<Vocab);
                Wide h=0;
                for(int k=1;k<=MaxN && k<=j-off+1;k++){
                    h=h*Base+src[j+1-k]+1;
                    auto t=grams[k-1].index<true>(src,src+j+1-k,h,k,j);
                    ++t->count;
                    if(j+1==end)++t->terminal;
                }
            }
            off=end;
        }
        assert(off==n);
    }
    void score(const Word* query, Word len, float* out){
        Word den[MaxN]={};
        for(Word j=0;j<len;j++){
            Wide h=0;
            Word d=0;
            double logp=0;
            double uni=0;
            for(int k=1;k<=MaxN&&k<=j+1;k++){
                h=h*Base+query[j+1-k]+1;
                auto t=grams[k-1].index<false>(corpus,query+j+1-k,h,k,0);
                const Word c=t?t->count:0;
                if(k==1){
                    uni=(c+Prior)/(double(n)+Vocab*Prior);
                    logp=uni;
                }else{
                    assert(c<=d);
                    logp=(c+Smooth*logp)/(double(d)+Smooth);
                }
                d=den[k-1];
                den[k-1]=t?t->count-t->terminal:0;
            }
            // Context k for the next word is the suffix of length k ending
            // here, not the suffix of the same length one word earlier.
            out[j*2]=-std::log2(uni);
            out[j*2+1]=-std::log2(logp);
        }
    }
};

extern "C" void evaluate(const Word* train,Word n,const Word* lengths,Word docs,
                         const Word* target,const Word* tlens,Word tdocs,float* result){
    Predictor m(train,n,lengths,docs);
    Word start=0;
    for(Word i=0;i<tdocs;i++){
        m.score(target+start,tlens[i],result+2*start);
        start+=tlens[i];
    }
}
