// Independent SPIN-Brakedown PCS benchmark using the authors' SPIN library.
// Protocol and challenge order: ladnir/spin_codes, research/paper/pcs.tex.
// This driver does not share a wire format or a transcript with Hypercat.
// It measures honest execution and checks proof handling. It is not a production API.
#include <spin/Code.h>
#include <blake3.h>
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using std::size_t;
using std::vector;
using std::span;
using byte = std::uint8_t;
using F = unsigned __int128;
using Digest = std::array<byte,32>;
struct alignas(64) Stripe { byte b[64]; };
using Matrix = vector<Stripe>;
constexpr unsigned PACK=512, LOG_PACK=9, Q=2045;
static_assert(std::endian::native==std::endian::little && sizeof(F)==16);
static_assert(sizeof(Stripe)==64 && sizeof(Digest)==32);
void check(bool ok,const char *message){
    if(!ok)throw std::runtime_error(message);
}
double now(){
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string hex(const void *v,size_t n){
    const byte *p=static_cast<const byte*>(v);
    std::ostringstream os;
    for(size_t i=0;i<n;++i)os<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(p[i]);
    return os.str();
}
Digest hash(const void *data,size_t len){
    Digest out;
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h,data,len);
    blake3_hasher_finalize(&h,out.data(),out.size());
    return out;
}
// Polynomial-basis GF(2^128) with x^128 + x^7 + x^2 + x + 1.
// The scalar routine is used only for independent field arithmetic tests.
F slow_mul(F x,F y){
    F z=0;
    for(unsigned i=0;i<128;i++){
        if(y&1)z^=x;
        x=(x<<1)^((x>>127)?0x87:0);
        y>>=1;
    }
    return z;
}
inline F mul(F x,F y){
    const __m128i a=std::bit_cast<__m128i>(x),b=std::bit_cast<__m128i>(y);
    const auto u=_mm_clmulepi64_si128(a,b,0x00);
    const auto v=_mm_clmulepi64_si128(a,b,0x11);
    const auto w=_mm_xor_si128(_mm_clmulepi64_si128(a,b,0x01),_mm_clmulepi64_si128(a,b,0x10));
    const F lo=std::bit_cast<F>(_mm_xor_si128(u,_mm_slli_si128(w,8)));
    const F hi=std::bit_cast<F>(_mm_xor_si128(v,_mm_srli_si128(w,8)));
    const F carry=(hi>>127)^(hi>>126)^(hi>>121);
    const F r=hi^carry;
    return lo^r^(r<<1)^(r<<2)^(r<<7);
}
vector<F> eq(span<const F> z){
    vector<F> result(size_t(1)<<z.size());
    result[0]=1;
    size_t n=1;
    for(F x:z){
        for(size_t i=0;i<n;i++){
            const F r=mul(result[i],x);
            result[i+n]=r;result[i]^=r;
        }
        n*=2;
    }
    return result;
}
struct Transcript {
    blake3_hasher state;
    Transcript(){blake3_hasher_init(&state);}
    void put(const char *label,const void *p,size_t len){
        const uint64_t n=std::strlen(label),l=len;
        blake3_hasher_update(&state,&n,8);
        blake3_hasher_update(&state,label,n);
        blake3_hasher_update(&state,&l,8);
        blake3_hasher_update(&state,p,len);
    }
    void draw(const char *label,void *p,size_t len){
        const uint64_t n=len;
        put(label,&n,8);
        blake3_hasher_finalize(&state,static_cast<byte*>(p),len);
    }
};
struct Config {
    unsigned bits,logk;
    size_t k,n,r,stripes;
    spin::Code code;
    Digest id;
    Config(bool turbo,unsigned b,unsigned l):
        bits(b),logk(l),k(size_t(1)<<l),n(2*k),r(size_t(1)<<(b-l)),stripes(r/PACK),
        code({.message_size=k,
              .parameters=turbo?spin::Parameters::PacketRs8T64:spin::Parameters::T128S19,
              .route_seed=17,.inner_seed=41}){
        check(code.supports_forward(),"128-bit SPIN encoder required");
        check(r%PACK==0&&r/8>=2048&&n==code.code_size(),"invalid shape");
        Transcript t;
        const auto spec=code.descriptor();
        const uint64_t params[]={k,r,n,PACK,Q,0x87};
        t.put("SPIN-Brakedown-local-v1",spec.data(),spec.size());
        t.put("K,R,N,packed-rows,queries,field",params,sizeof(params));
        t.draw("parameter-id",id.data(),id.size());
    }
};
struct Statement{
    Digest root;
    vector<F> z;
    F y;
};
Transcript bind_claim(const Config &p,const Statement &c){
    Transcript t;
    t.put("parameters",p.id.data(),32);
    t.put("commitment",c.root.data(),32);
    t.put("point",c.z.data(),c.z.size()*sizeof(F));
    t.put("evaluation",&c.y,16);
    return t;
}
struct Weights{
    vector<F> beta,gamma;
    // Input bit order, least significant first: row[0..9), column,
    // then high row bits. This permutation is public and fixed.
    Weights(const Config &p,const vector<F> &z){
        check(z.size()==p.bits,"point length");
        vector<F> row(z.begin(),z.begin()+LOG_PACK);
        row.insert(row.end(),z.begin()+LOG_PACK+p.logk,z.end());
        beta=eq(row);
        gamma=eq(span<const F>(z).subspan(LOG_PACK,p.logk));
    }
};
struct Instance{
    Matrix input;
    vector<F> z;
    Instance(const Config &p,uint64_t seed):input(p.stripes*p.k),z(p.bits){
        constexpr size_t group=1u<<14;
        #pragma omp parallel for schedule(static)
        for(size_t off=0;off<input.size();off+=group){
            Transcript t;
            t.put("Boolean table",&seed,8);
            uint64_t i=off;
            t.put("batch",&i,8);
            t.draw("bits",input.data()+off,std::min(group,input.size()-off)*sizeof(Stripe));
        }
        Transcript t;
        t.put("evaluation point",&seed,8);
        t.draw("coordinates",z.data(),z.size()*sizeof(F));
    }
};
// Independent evaluation. A 4-bit table and column weights compute a
// scalar for each stripe. No intermediate value is reused in Open.
F evaluate(const Config &p,const Instance &s){
    Weights w(p,s.z);
    vector<F> values(p.stripes);
    #pragma omp parallel for schedule(static)
    for(size_t g=0;g<p.stripes;g++){
        F table[128][16];
        for(unsigned i=0;i<128;i++){
            auto *a=table[i];
            a[0]=0;
            for(unsigned j=1;j<16;j++)
                a[j]=a[j&(j-1)]^w.beta[g*PACK+4*i+std::countr_zero(j)];
        }
        F value=0;
        for(size_t j=0;j<p.k;j++){
            const byte *b=s.input[g*p.k+j].b;
            F y=0;
            for(unsigned i=0;i<64;i++)
                y^=table[2*i][b[i]&15]^table[2*i+1][b[i]>>4];
            value^=mul(y,w.gamma[j]);
        }
        values[g]=value;
    }
    F result=0;
    for(auto value:values)result^=value;
    return result;
}
// The encoder evaluates 512 binary messages in parallel. The column
// commitment is the BLAKE3 hash of all R/8 bytes, in increasing row order.
// Tiles avoid a second, fully transposed codeword. The resulting hash is
// identical to the ordinary contiguous-column BLAKE3 call in verify().
struct Commitment {
    Matrix encoded;
    vector<Digest> tree;
    vector<spin::Workspace> workspace;
    bool wide;
    vector<vector<F>> lane;
    double encode_s=0,leaf_s=0,parent_s=0;
    explicit Commitment(const Config &p):encoded(p.stripes*p.n),tree(2*p.n),
        wide(p.code.supports_forward(spin::Width::Bits512)){
        for(int i=0;i<omp_get_max_threads();++i){
            workspace.emplace_back(p.code.make_workspace(wide?spin::Width::Bits512:spin::Width::Bits128));
            if(!wide)lane.emplace_back(p.k+p.n);
        }
    }
    Digest commit(const Config &p,const Instance &s){
        const auto t0=now();
        #pragma omp parallel for schedule(static)
        for(size_t g=0;g<p.stripes;++g){
            const int tid=omp_get_thread_num();
            if(wide){
                p.code.forward<Stripe>(span<const Stripe>(s.input.data()+g*p.k,p.k),
                    span<Stripe>(encoded.data()+g*p.n,p.n),workspace[tid]);
            }else{
                // IMT on a test machine without AVX-512. The public code
                // applies the same map to every lane of a wide record.
                auto *v=lane[tid].data();
                for(unsigned b=0;b<4;++b){
                    for(size_t j=0;j<p.k;++j)std::memcpy(v+j,s.input[g*p.k+j].b+16*b,16);
                    p.code.forward<F>({v,p.k},{v+p.k,p.n},workspace[tid],spin::OutputStores::Cached);
                    for(size_t j=0;j<p.n;++j)std::memcpy(encoded[g*p.n+j].b+16*b,v+p.k+j,16);
                }
            }
        }
        const auto t1=now();
        constexpr size_t COLS=32,ROWS=128;
        #pragma omp parallel
        {
            vector<Stripe> tile(COLS*(ROWS+1));
            blake3_hasher h[COLS];
            #pragma omp for schedule(static)
            for(size_t j=0;j<p.n;j+=COLS){
                for(auto &x:h)blake3_hasher_init(&x);
                for(size_t g=0;g<p.stripes;g+=ROWS){
                    const auto nr=std::min(ROWS,p.stripes-g);
                    for(size_t i=0;i<nr;i++){
                        const Stripe *v=encoded.data()+(g+i)*p.n+j;
                        for(size_t c=0;c<COLS;++c)tile[c*(ROWS+1)+i]=v[c];
                    }
                    for(size_t c=0;c<COLS;++c)
                        blake3_hasher_update(h+c,tile.data()+c*(ROWS+1),nr*sizeof(Stripe));
                }
                for(size_t c=0;c<COLS;++c)blake3_hasher_finalize(h+c,tree[p.n+j+c].data(),32);
            }
        }
        const auto t2=now();
        for(size_t n=p.n/2;n>0;n>>=1){
            #pragma omp parallel for schedule(static) if(n>=512)
            for(size_t j=n;j<2*n;j++)tree[j]=hash(tree.data()+2*j,64);
        }
        const auto t3=now();
        encode_s=t1-t0;leaf_s=t2-t1;parent_s=t3-t2;
        return tree[1];
    }
};
struct alignas(32) Pair { F test,eval; };
static_assert(sizeof(Pair)==32);
struct Tables {
    __m256i data[64][256];
    void set(const F *alpha,const F *beta){
        for(unsigned i=0;i<64;i++){
            data[i][0]=_mm256_setzero_si256();
            for(unsigned b=0;b<8;b++){
                const auto coeff=std::bit_cast<__m256i>(Pair{alpha[i*8+b],beta[i*8+b]});
                for(unsigned j=0;j<(1u<<b);j++)
                    data[i][j+(1u<<b)]=_mm256_xor_si256(data[i][j],coeff);
            }
        }
    }
    inline void add(Pair &v,const byte *column) const {
        __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
        #pragma GCC unroll 4
        for(unsigned i=0;i<64;i+=4){
            a=_mm256_xor_si256(a,data[i][column[i]]);
            b=_mm256_xor_si256(b,data[i+1][column[i+1]]);
            c=_mm256_xor_si256(c,data[i+2][column[i+2]]);
            d=_mm256_xor_si256(d,data[i+3][column[i+3]]);
        }
        const auto t=_mm256_xor_si256(_mm256_xor_si256(a,b),_mm256_xor_si256(c,d));
        v=std::bit_cast<Pair>(_mm256_xor_si256(std::bit_cast<__m256i>(v),t));
    }
};
struct Fold {
    vector<vector<Pair>> partial;
    vector<Tables> tables;
    explicit Fold(size_t width):partial(omp_get_max_threads(),vector<Pair>(width)),tables(omp_get_max_threads()){}
    // source(g,j) addresses a group of 512 bits for one column. The prover
    // supplies the unencoded table. The verifier only supplies opened columns.
    template<class Source> void run(const Config &p,const vector<F> &alpha,const vector<F> &beta,
                                   size_t width,Source source,vector<F> &mt,vector<F> &me){
        check(width<=partial[0].size() && alpha.size()==p.r && beta.size()==p.r,"fold lengths");
        mt.resize(width);me.resize(width);
        #pragma omp parallel
        {
            int tid=omp_get_thread_num();
            auto &acc=partial[tid];
            auto &tab=tables[tid];
            std::fill_n(acc.begin(),width,Pair{});
            #pragma omp for schedule(static)
            for(size_t g=0;g<p.stripes;++g){
                tab.set(alpha.data()+g*PACK,beta.data()+g*PACK);
                for(size_t j=0;j<width;++j)tab.add(acc[j],source(g,j));
            }
            #pragma omp for schedule(static)
            for(size_t j=0;j<width;++j){
                F a=0,b=0;
                for(int l=0;l<omp_get_num_threads();l++){
                    a^=partial[l][j].test;b^=partial[l][j].eval;
                }
                mt[j]=a;me[j]=b;
            }
        }
    }
};
vector<size_t> sample(Transcript &t,const Config &p,const vector<F> &mt,const vector<F> &me){
    t.put("m-test",mt.data(),p.k*16);
    t.put("m-eval",me.data(),p.k*16);
    std::array<uint32_t,Q> raw;
    t.draw("column-indices",raw.data(),sizeof(raw));
    vector<size_t> idx;
    for(auto u:raw)idx.push_back(u&(p.n-1));
    std::sort(idx.begin(),idx.end());
    idx.erase(std::unique(idx.begin(),idx.end()),idx.end());
    return idx;
}
// The transcript gives the sorted unique indices. Send sibling hashes
// only for nodes whose siblings are absent, in level/left-to-right order.
vector<size_t> authentication_nodes(size_t n,const vector<size_t> &idx){
    vector<size_t> frontier=idx,nodes;
    while(n>1){
        size_t end=0;
        for(size_t j=0;j<frontier.size();++j){
            size_t x=frontier[j];
            if(j+1<frontier.size() && frontier[j+1]==(x^1))++j;
            else nodes.push_back(n+(x^1));
            frontier[end++]=x>>1;
        }
        frontier.resize(end);
        n>>=1;
    }
    return nodes;
}
struct Proof{
    vector<F> mt,me;
    Matrix columns;
    vector<Digest> path;
    explicit Proof(const Config &p):mt(p.k),me(p.k){
        columns.reserve(p.stripes*Q);
        path.reserve((p.logk+1)*Q);
    }
    size_t bytes()const{
        return (mt.size()+me.size())*16+columns.size()*sizeof(Stripe)+path.size()*32;
    }
    // A minimal wire encoding. All lengths are implicit in public
    // parameters and the verifier's Fiat-Shamir column samples.
    vector<byte> serialize()const{
        vector<byte> wire(bytes());
        size_t off=0;
        auto put=[&](const auto &x){
            const size_t n=x.size()*sizeof(x[0]);
            if(n)std::memcpy(wire.data()+off,x.data(),n);
            off+=n;
        };
        put(mt);put(me);put(columns);put(path);
        check(off==bytes(),"wire size");
        return wire;
    }
};
struct Prover {
    Fold fold;
    vector<F> alpha;
    Proof proof;
    double fold_s=0,auth_s=0;
    size_t unique=0;
    explicit Prover(const Config &p):fold(p.k),alpha(p.r),proof(p){}
    void open(const Config &p,const Instance &s,const Commitment &data,const Statement &c){
        const auto t0=now();
        auto t=bind_claim(p,c);
        t.draw("testing-vector",alpha.data(),alpha.size()*16);
        Weights w(p,c.z);
        fold.run(p,alpha,w.beta,p.k,[&](size_t g,size_t j){return s.input[g*p.k+j].b;},proof.mt,proof.me);
        const auto t1=now();
        const auto idx=sample(t,p,proof.mt,proof.me);
        unique=idx.size();
        proof.columns.resize(p.stripes*unique);
        // Traverse each source stripe once. Its sampled column positions are sorted.
        #pragma omp parallel for schedule(static)
        for(size_t g=0;g<p.stripes;g++)
            for(size_t j=0;j<unique;j++)
                proof.columns[j*p.stripes+g]=data.encoded[g*p.n+idx[j]];
        const auto nodes=authentication_nodes(p.n,idx);
        proof.path.resize(nodes.size());
        for(size_t i=0;i<nodes.size();++i)proof.path[i]=data.tree[nodes[i]];
        fold_s=t1-t0; auth_s=now()-t1;
    }
};
bool authenticate(size_t n,const Digest &root,const vector<size_t> &idx,
                  const Matrix &columns,size_t stripes,const vector<Digest> &path){
    if(idx.empty()||columns.size()!=stripes*idx.size())return false;
    vector<Digest> layer(idx.size());
    #pragma omp parallel for schedule(static)
    for(size_t j=0;j<idx.size();j++)
        layer[j]=hash(columns.data()+j*stripes,stripes*sizeof(Stripe));
    auto pos=idx;
    size_t next=0;
    while(n>1){
        size_t count=0;
        for(size_t j=0;j<pos.size();j++){
            const size_t x=pos[j];
            Digest children[2];
            children[x&1]=layer[j];
            if((x&1)==0&&j+1<pos.size()&&pos[j+1]==x+1)children[1]=layer[++j];
            else{
                if(next>=path.size())return false;
                children[1-(x&1)]=path[next++];
            }
            layer[count]=hash(children,sizeof(children));
            pos[count++]=x/2;
        }
        pos.resize(count);
        n/=2;
    }
    return next==path.size()&&pos.size()==1&&pos[0]==0&&layer[0]==root;
}
struct Verifier{
    Fold fold;
    vector<F> alpha,test,eval,encoded_t,encoded_e;
    spin::Workspace wt,we;
    explicit Verifier(const Config &p):fold(Q),alpha(p.r),encoded_t(p.n),encoded_e(p.n),
        wt(p.code.make_workspace()),we(p.code.make_workspace()){}
    bool verify(const Config &p,const Statement &c,const Proof &proof){
        if(c.z.size()!=p.bits||proof.mt.size()!=p.k||proof.me.size()!=p.k)return false;
        auto t=bind_claim(p,c);
        t.draw("testing-vector",alpha.data(),alpha.size()*16);
        const auto idx=sample(t,p,proof.mt,proof.me);
        if(!authenticate(p.n,c.root,idx,proof.columns,p.stripes,proof.path))return false;
        Weights w(p,c.z);
        F y=0;
        for(size_t i=0;i<p.k;++i)y^=mul(w.gamma[i],proof.me[i]);
        if(y!=c.y)return false;
        fold.run(p,alpha,w.beta,idx.size(),[&](size_t g,size_t j){
            return proof.columns[j*p.stripes+g].b;
        },test,eval);
        #pragma omp parallel sections num_threads(2) if(omp_get_max_threads()>=2)
        {
            #pragma omp section
            p.code.forward<F>(proof.mt,encoded_t,wt);
            #pragma omp section
            p.code.forward<F>(proof.me,encoded_e,we);
        }
        for(size_t j=0;j<idx.size();j++)
            if(test[j]!=encoded_t[idx[j]]||eval[j]!=encoded_e[idx[j]])return false;
        return true;
    }
};
// Decode a received byte sequence without access to the input or Merkle tree.
bool decode(const Config &p,const Statement &c,span<const byte> buf,Proof &d){
    if(c.z.size()!=p.bits||buf.size()<32*p.k)return false;
    d.mt.resize(p.k);d.me.resize(p.k);
    std::memcpy(d.mt.data(),buf.data(),16*p.k);
    std::memcpy(d.me.data(),buf.data()+16*p.k,16*p.k);
    auto t=bind_claim(p,c);
    vector<F> alpha(p.r);
    t.draw("testing-vector",alpha.data(),alpha.size()*16);
    auto idx=sample(t,p,d.mt,d.me);
    auto nodes=authentication_nodes(p.n,idx);
    const size_t columns=p.stripes*idx.size();
    if(buf.size()!=32*p.k+columns*sizeof(Stripe)+nodes.size()*32)return false;
    d.columns.resize(columns);
    d.path.resize(nodes.size());
    std::memcpy(d.columns.data(),buf.data()+32*p.k,columns*sizeof(Stripe));
    if(!nodes.empty())std::memcpy(d.path.data(),buf.data()+32*p.k+columns*sizeof(Stripe),nodes.size()*32);
    return true;
}
void test_field(){
    F a=1,b=7;
    for(unsigned i=0;i<1024;i++){
        a=a*0xad812c576a7ef56bULL+213;
        b=b*0x85ad56ec492fd6abULL+197;
        check(slow_mul(a,b)==mul(a,b),"inconsistent field product");
    }
    const vector<F> z={a,b,a^b,0,1};
    const auto weights=eq(z);
    for(size_t i=0;i<weights.size();i++){
        F e=1;
        for(size_t j=0;j<z.size();j++)e=slow_mul(e,z[j]^F(1-((i>>j)&1)));
        check(e==weights[i],"evaluation weights");
    }
}
void validate(const Config &p,const Instance &s,const Statement &c,Proof &d,Verifier &v,
              const vector<byte> &wire){
    const auto reject=[&](){check(!v.verify(p,c,d),"corrupted opening accepted");};
    d.mt[0]^=1;reject();d.mt[0]^=1;
    d.me.back()^=1;reject();d.me.back()^=1;
    d.columns.front().b[0]^=1;reject();d.columns.front().b[0]^=1;
    d.path.back()[2]^=1;reject();d.path.back()[2]^=1;
    auto bad=c;bad.y^=1;check(!v.verify(p,bad,d),"changed evaluation");
    bad=c;bad.root[0]^=1;check(!v.verify(p,bad,d),"changed root");
    bad=c;bad.z[3]^=1;check(!v.verify(p,bad,d),"changed point");
    check(!decode(p,c,span<const byte>(wire).first(wire.size()-1),d),"truncated wire");
    check(v.verify(p,c,d),"restored proof");
    // Two independently computed folds on a selection of data columns.
    const Weights w(p,c.z);
    auto tx=bind_claim(p,c);
    vector<F> alpha(p.r);
    tx.draw("testing-vector",alpha.data(),alpha.size()*16);
    for(size_t j:{size_t(0),p.k/2+1,p.k-1}){
        F m=0,e=0;
        for(size_t i=0;i<p.r;i++){
            const auto &rec=s.input[(i/PACK)*p.k+j];
            if((rec.b[(i%PACK)/8]>>(i%8))&1){m^=alpha[i];e^=w.beta[i];}
        }
        check(d.mt[j]==m&&d.me[j]==e,"fold bit order");
    }
}
int run(int argc,char **argv){
    check(argc==6,"usage: spin-pcs {imt|turbo} log_bits log_K trial {check|time}");
    const std::string mode=argv[1],test=argv[5];
    const unsigned bits=std::stoul(argv[2]),logk=std::stoul(argv[3]),trial=std::stoul(argv[4]);
    check(mode=="imt"||mode=="turbo","unknown encoder");
    check(test=="check"||test=="time","invalid test mode");
    check((logk==16||logk==18)&&bits>=logk+14&&bits<=37&&trial<=99,"unsupported size or trial");
    omp_set_dynamic(0);
    int workers=0;
    #pragma omp parallel
    {
        #pragma omp single
        workers=omp_get_num_threads();
    }
    check(workers>=1&&workers==omp_get_max_threads(),"worker count");
    test_field();
    const double tprep=now();
    Config p(mode=="turbo",bits,logk);
    const double setup=now()-tprep;
    const auto backend=p.code.backend();
    const char *chosen=backend==spin::Backend::Avx512?"avx512":
                       backend==spin::Backend::Avx2Gfni?"avx2-gfni":
                       backend==spin::Backend::Avx2?"avx2":"other";
    const uint64_t seed=0x51f01d0000000000ULL+trial;
    Instance s(p,seed);
    Commitment data(p);
    Prover prover(p);
    Verifier verifier(p);
    const double claim_start=now();
    Statement c{{},s.z,evaluate(p,s)};
    const double claim=now()-claim_start;
    const double t0=now();
    c.root=data.commit(p,s);
    const double t1=now();
    prover.open(p,s,data,c);
    const double t2=now();
    const auto wire=prover.proof.serialize();
    const auto digest=hash(wire.data(),wire.size());
    Proof received(p);
    check(decode(p,c,wire,received),"decode error");
    const double v0=now();
    check(verifier.verify(p,c,received),"verification failure");
    const double v1=now();
    if(test=="check")validate(p,s,c,received,verifier,wire);
    std::cout<<std::setprecision(16)
        <<"{\"profile\":\""<<mode<<"\",\"workers\":"<<workers
        <<",\"backend\":\""<<chosen<<"\",\"wide512\":"<<int(data.wide)
        <<",\"log_bits\":"<<bits<<",\"log_k\":"<<logk<<",\"packed_rows\":"<<PACK
        <<",\"trial\":"<<trial<<",\"row_count\":"<<p.r<<",\"queries\":"<<Q
        <<",\"unique\":"<<prover.unique<<",\"path_hashes\":"<<received.path.size()
        <<",\"input_bytes\":"<<s.input.size()*64<<",\"proof_bytes\":"<<wire.size()
        <<",\"claim\":\""<<hex(&c.y,16)<<"\",\"cm_hash\":\""<<hex(c.root.data(),32)
        <<"\",\"proof_hash\":\""<<hex(digest.data(),32)<<"\",\"setup_s\":"<<setup
        <<",\"claim_s\":"<<claim<<",\"commit_s\":"<<t1-t0<<",\"encode_s\":"<<data.encode_s
        <<",\"leaves_s\":"<<data.leaf_s<<",\"parents_s\":"<<data.parent_s
        <<",\"open_s\":"<<t2-t1<<",\"fold_s\":"<<prover.fold_s<<",\"auth_s\":"<<prover.auth_s
        <<",\"prover_s\":"<<t2-t0<<",\"verifier_ms\":"<<(v1-v0)*1000
        <<",\"accepted\":true,\"extra_checks\":"<<(test=="check"?"true":"false")<<"}\n";
    return 0;
}
}
int main(int argc,char **argv){
    try{return run(argc,argv);}
    catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
