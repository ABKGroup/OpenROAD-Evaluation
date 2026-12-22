// Index query windows by a rolling hash; verify every retrieval against
// token IDs. Bounded by the smaller side, without retaining reference text.
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cassert>

using Word=uint32_t;
using Wide=uint64_t;
constexpr Wide B=UINT64_C(0x9e3779b185ebca87);
struct Item{Wide h;Word pos;Word count;};
struct Lookup{
    const Word *query;
    Word k,mask;
    Wide power;
    std::vector<Item> table;
    std::vector<unsigned char> found;
    std::vector<Word> group;
    Word incoming=0, *outgoing=nullptr;
    Lookup(const Word* q,Word n,Word k):query(q),k(k),power(1) {
        Word m=1;
        while(m*0.72<n)m*=2;
        table.resize(m);
        found.resize(m);
        mask=m-1;
        for(Word j=0;j<k;j++)power*=B;
    }
    template<int mode>
    void visit(const Word* z,Word n,Word base,unsigned char flag,unsigned char* dst) {
        if(n<k)return;
        Wide h=0;
        for(Word i=0;i<k;i++)h=h*B+z[i]+1;
        for(Word j=0;j+k<=n;++j){
            if(j)h=h*B+z[j+k-1]+1-power*(z[j-1]+1);
            Word slot=(h^(h>>32))&mask;
            while(table[slot].count){
                auto v=table[slot];
                if(v.h==h&&!std::memcmp(query+v.pos,z+j,k*sizeof(Word)))break;
                slot=(slot+1)&mask;
            }
            if(mode==0){
                auto &v=table[slot];
                if(!v.count){v.pos=base+j;v.h=h;}
                ++v.count;
            } else if(mode==1){
                if(table[slot].count){
                    found[slot]|=flag;
                    if(incoming){
                        // One nonzero ID per axis, or 65535 when several groups match.
                        Word pair=group[slot];
                        for(Word shift:{0u,16u}){
                            Word g=(incoming>>shift)&65535, prior=(pair>>shift)&65535;
                            if(g && g!=prior)pair|=(prior?65535:g)<<shift;
                        }
                        group[slot]=pair;
                    }
                }
            } else {
                assert(table[slot].count);
                dst[base+j]=found[slot];
                if(outgoing)outgoing[base+j]=group[slot];
            }
        }
    }
};
extern "C" void* build(const Word *q,Word n,Word k,const Word* lengths,Word ndocs) {
    auto *p=new Lookup(q,n,k);
    Word off=0;
    for(Word i=0;i<ndocs;i++){
        p->visit<0>(q+off,lengths[i],off,0,nullptr);
        off+=lengths[i];
    }
    assert(off==n);
    return p;
}
extern "C" void lookup(void* ctx,const Word* text,Word n,unsigned char flag){
    static_cast<Lookup*>(ctx)->visit<1>(text,n,0,flag,nullptr);
}
extern "C" void tag(void* ctx,Word ids){
    auto *p=static_cast<Lookup*>(ctx);
    if(p->group.empty())p->group.resize(p->table.size());
    p->incoming=ids;
}
extern "C" void retrieve(void* ctx,Word* dst){
    static_cast<Lookup*>(ctx)->outgoing=dst;
}
extern "C" void finish(void* ctx,const Word* lengths,Word n,unsigned char* dst,Wide *buckets){
    auto *p=static_cast<Lookup*>(ctx);
    Word off=0;
    for(Word i=0;i<n;i++){
        p->visit<2>(p->query+off,lengths[i],off,0,dst);
        off+=lengths[i];
    }
    for(size_t j=0;j<p->table.size();j++){
        if(p->table[j].count)buckets[p->found[j]]++;
    }
    delete p;
}
