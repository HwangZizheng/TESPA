// Exact max-product projection for retained weighted edges and all published
// unconstrained 1-3-hop rules. Each stage shares prefixes across rule heads.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
using namespace std;
namespace fs=std::filesystem;
struct Edge { int to; float w; };
#pragma pack(push,1)
struct StoredEdge { uint16_t to; float w; };
#pragma pack(pop)
static_assert(sizeof(StoredEdge)==6);
struct Historical { size_t edge,start,end; float neural; int relation; };
struct Prefix { int parent,relation; };
using Fact = array<int,4>;

template<class T> void read_n(istream& f, T* data,size_t n) {
    if(n && !f.read(reinterpret_cast<char*>(data),sizeof(T)*n)) throw runtime_error("short read");
}

// Slabs keep memory proportional to realized edges when the final size of an
// incoming GPU-generated graph is unknown. No second multi-GB copy on growth.
struct EdgeStore {
    static constexpr size_t bits=20, cap=size_t(1)<<bits, mask=cap-1;
    vector<unique_ptr<StoredEdge[]>> blocks;
    size_t used=0;
    void push_back(Edge value) {
        if(!(used&mask)) blocks.emplace_back(new StoredEdge[cap]);
        blocks[used>>bits][used&mask]={static_cast<uint16_t>(value.to),value.w};
        used++;
    }
    size_t size() const {return used;}
    StoredEdge& operator[](size_t i) {return blocks[i>>bits][i&mask];}
    const StoredEdge& operator[](size_t i) const {return blocks[i>>bits][i&mask];}
};
template<class T> vector<T> read_all(const fs::path& p) {
    ifstream f(p,ios::binary|ios::ate);
    size_t n=size_t(f.tellg()); if(!f || n%sizeof(T)) throw runtime_error("bad input");
    f.seekg(0); vector<T> items(n/sizeof(T)); read_n(f,items.data(),items.size());return items;
}
template<class T> void write_all(const fs::path& p,const vector<T>& data) {
    ofstream f(p,ios::binary);
    if(!f.write(reinterpret_cast<const char*>(data.data()),sizeof(T)*data.size())) throw runtime_error("write failed");
}

struct Graph {
    int ne,nr;
    vector<size_t> offsets;
    vector<int> days;
    EdgeStore edges;
    vector<float> outgoing_max;
    vector<float> static_incoming_max,incoming_max;
    vector<int> historical_rows;
    vector<Historical> history;
    Graph(int ne_,int nr_,const fs::path& kbc,const vector<Fact>& facts):ne(ne_),nr(nr_) {
        if(ne>65536) throw runtime_error("packed graph requires at most 65536 entities");
        vector<array<int,3>> observations;
        for(auto [s,r,o,t]:facts) {
            observations.push_back({r*ne+s,o,t});
            observations.push_back({(nr+r)*ne+o,s,t});
        }
        sort(observations.begin(),observations.end());
        ifstream input;
        if(kbc!="stdin") {
            input.open(kbc,ios::binary);
            if(!input) throw runtime_error("missing neural graph");
        }
        istream& file=kbc=="stdin"?cin:static_cast<istream&>(input);
        const int batch=256;
        vector<int> lengths(batch),obj;
        vector<float> weights;
        size_t pos=0;
        if(getenv("INFER_BOUND_OBJECTS")) static_incoming_max.resize(size_t(2)*nr*ne);
        offsets.reserve(size_t(2)*ne*nr+1);
        for(int r=0;r<2*nr;r++) for(int begin=0;begin<ne;begin+=batch) {
            int nrow=min(ne-begin,batch), n=0;
            read_n(file,lengths.data(),nrow);
            for(int i=0;i<nrow;i++) n+=lengths[i];
            obj.resize(n);weights.resize(n);
            read_n(file,obj.data(),n);read_n(file,weights.data(),n);
            int cur=0;
            for(int i=0;i<nrow;i++) {
                int row=r*ne+begin+i;
                offsets.push_back(edges.size());
                int end=cur+lengths[i];
                bool historical_row=pos<observations.size() && observations[pos][0]==row;
                if(historical_row) historical_rows.push_back(row);
                float max_w=0.f;
                while(cur<end || (pos<observations.size() && observations[pos][0]==row)) {
                    int known=(pos<observations.size() && observations[pos][0]==row)?observations[pos][1]:ne;
                    int kobj=cur<end?obj[cur]:ne;
                    int o=min(known,kobj);
                    float w=0.f;
                    if(o==kobj) w=weights[cur++];
                    if(o==known) {
                        size_t first=days.size();
                        do {days.push_back(observations[pos++][2]);}
                        while(pos<observations.size() && observations[pos][0]==row && observations[pos][1]==o);
                        history.push_back({edges.size(),first,days.size(),w,r});
                    }
                    edges.push_back({o,w});
                    max_w=max(max_w,w);
                    if(!static_incoming_max.empty()) {
                        auto& incoming=static_incoming_max[r*ne+o];
                        incoming=max(incoming,w);
                    }
                }
                outgoing_max.push_back(max_w);
            }
        }
        offsets.push_back(edges.size());
        if(pos!=observations.size()) throw runtime_error("incomplete history index");
        cerr<<"Loaded directed edges incl. observed "<<edges.size()<<", historical "<<history.size()<<endl;
    }
    void set_time(int ts,int step) {
        const double temporal_tau=getenv("INFER_TAU")?stod(getenv("INFER_TAU")):15.;
        if(!(temporal_tau>0.)) throw runtime_error("invalid temporal tau");
        incoming_max=static_incoming_max;
        for(const auto& h:history) {
            auto first=days.begin()+h.start, last=days.begin()+h.end;
            auto next=lower_bound(first,last,ts);
            if(next==first) {edges[h.edge].w=h.neural;continue;}
            double f=sqrt(double(next-first-1));
            double recency=1./sqrt(double(ts-*(next-1))/step);
            edges[h.edge].w=float(min(1.,recency+(1./(1.+exp(-f/temporal_tau))-.5)*f*h.neural));
            if(!incoming_max.empty()) {
                const auto& e=edges[h.edge];
                auto& incoming=incoming_max[h.relation*ne+e.to];
                incoming=max(incoming,e.w);
            }
        }
        for(int row:historical_rows) {
            float value=0;
            for(size_t i=offsets[row];i<offsets[row+1];i++) value=max(value,edges[i].w);
            outgoing_max[row]=value;
        }
    }
    float weight(int row,int object) const {
        size_t low=offsets[row],high=offsets[row+1];
        while(low<high) {
            size_t mid=low+(high-low)/2;
            if(edges[mid].to<object) low=mid+1;
            else high=mid;
        }
        return low<offsets[row+1] && edges[low].to==object ? edges[low].w : 0.f;
    }
};

void solve(const fs::path& dir,Graph& graph,int step,double graph_seconds,bool force_brute=false) {
    int ne=graph.ne,nr=graph.nr;
    auto queries=read_all<array<int,2>>(dir/"keys");
    auto elapsed=[](auto since) {
        return chrono::duration<double>(chrono::steady_clock::now()-since).count();
    };
    ofstream times(dir/"timing.txt");
    times<<"graph_seconds "<<graph_seconds<<endl;
    vector<Prefix> prefixes{{-1,-1}};
    vector<vector<pair<int,double>>> heads(nr);
    map<pair<int,int>,int> trie;
    int head,len; double c;
    ifstream rulefile(dir/"rules");
    while(rulefile>>head>>c>>len) {
        int previous=0;
        for(int i=0;i<len;i++) {
            int r;rulefile>>r;
            auto [it,added]=trie.emplace(make_pair(previous,r),int(prefixes.size()));
            if(added) prefixes.push_back({previous,r});
            previous=it->second;
        }
        heads.at(head).emplace_back(previous,c);
    }
    vector<int> ids(queries.size()*10,-1);
    vector<int> supported(queries.size());
    vector<double> scores(queries.size()*10);
    const char* workers=getenv("INFER_PROJECTION_THREADS");
    const int threads=workers?max(1,stoi(workers)):2;
    const char* resume=getenv("INFER_SNAPSHOT_DIR");
    string cache_directory;
    if(fs::exists(dir/"snapshot_cache.txt")) {
        ifstream cfg(dir/"snapshot_cache.txt");
        getline(cfg,cache_directory);
        resume=cache_directory.c_str();
    }
    bool bounded=!force_brute && getenv("INFER_BOUND_HEADS")!=nullptr;
    bool object_bound=bounded && getenv("INFER_BOUND_OBJECTS")!=nullptr;
    vector<int> depth(prefixes.size());
    for(size_t j=1;j<prefixes.size();j++) depth[j]=1+depth[prefixes[j].parent];
    vector<double> coarse_floor(queries.size(),0.);
    if(bounded && fs::exists(dir/"lower")) {
        coarse_floor=read_all<double>(dir/"lower");
        if(coarse_floor.size()!=queries.size()) throw runtime_error("misaligned score bound");
    }
    for(size_t q0=0;q0<queries.size();) {
        int ts=queries[q0][1]; size_t q1=q0+1;
        while(q1<queries.size() && queries[q1][1]==ts) q1++;
        fs::path checkpoint;
        if(resume) {
            checkpoint=fs::path(resume)/("t"+to_string(ts)+".bin");
            if(fs::exists(checkpoint)) {
                ifstream cached(checkpoint,ios::binary);
                size_t m=q1-q0;
                read_n(cached,ids.data()+10*q0,10*m);
                read_n(cached,scores.data()+10*q0,10*m);
                read_n(cached,supported.data()+q0,m);
                if(cached.peek()!=EOF) throw runtime_error("oversized snapshot checkpoint");
                q0=q1;continue;
            }
        }
        auto update_start=chrono::steady_clock::now();
        graph.set_time(ts,step);
        auto inference_start=chrono::steady_clock::now();
        double update_s=chrono::duration<double>(inference_start-update_start).count();
        #pragma omp parallel num_threads(threads)
        {
            vector<vector<Edge>> paths(prefixes.size());
            vector<float> maximum(ne);
            vector<double> log_survival(ne);
            vector<int> touched;
            vector<int> cached(prefixes.size(),-1);
            vector<int> sorted(prefixes.size(),-1);
            vector<float> max_path(prefixes.size(),0.f);
            vector<double> survival(ne);
            vector<pair<double,int>> candidates;
            unordered_map<size_t,float> endpoint_cache;
            #pragma omp for schedule(dynamic,1)
            for(int qi=int(q0);qi<int(q1);qi++) {
                vector<pair<double,int>> best;
                paths[0].assign(1,Edge{queries[qi][0],1.f});
                auto project=[&](size_t j) {
                    auto [previous,r]=prefixes[j];
                    auto& next=paths[j];next.clear();
                    for(auto [mid,start]:paths[previous]) {
                        int row=r*ne+mid;
                        for(size_t i=graph.offsets[row];i<graph.offsets[row+1];i++) {
                            auto [o,w]=graph.edges[i];
                            float candidate=start*w;
                            if(candidate>maximum[o]) {
                                if(maximum[o]==0) touched.push_back(o);
                                maximum[o]=candidate;
                            }
                        }
                    }
                    for(int o:touched) {next.push_back({o,maximum[o]});maximum[o]=0;}
                    touched.clear();
                };
                auto ensure=[&](auto&& self,int j)->void {
                    if(j==0 || cached[j]==qi) return;
                    self(self,prefixes[j].parent);
                    project(j);cached[j]=qi;
                };
                auto rank_head=[&](int r,bool one_hop) {
                    // Materialize required prefixes before borrowing touched
                    // for vote aggregation, since projection uses the same scratch.
                    for(auto [p,confidence]:heads[r]) if(!one_hop || depth[p]==1) ensure(ensure,p);
                    for(auto [p,confidence]:heads[r]) {
                      if(one_hop && depth[p]>1) continue;
                      for(auto [o,val]:paths[p]) {
                        if(log_survival[o]==0) touched.push_back(o);
                        log_survival[o]+=-log1p(-confidence*val);
                      }
                    }
                    for(int o:touched) {
                        if(!one_hop && !bounded) supported[qi]++;
                        double score=round((-expm1(-log_survival[o]))*1.e12)/1.e12;
                        log_survival[o]=0;
                        pair<double,int> item{score,-(r*ne+o)};
                        if(best.size()==10 && item<=best.back()) continue;
                        best.insert(lower_bound(best.begin(),best.end(),item,greater<pair<double,int>>()),item);
                        if(best.size()>10) best.pop_back();
                    }
                    touched.clear();
                };
                // For a handful of surviving output objects, index their last
                // edge in each sorted adjacency row and reuse exact prefix
                // projections. The outgoing and incoming maxima only skip
                // products that cannot improve this endpoint's current value.
                endpoint_cache.clear();
                auto endpoint=[&](int p,int o) {
                    auto [prev,r]=prefixes[p];
                    if(!prev) return graph.weight(r*ne+queries[qi][0],o);
                    size_t key=size_t(p)*ne+o;
                    auto lookup=endpoint_cache.find(key);
                    if(lookup!=endpoint_cache.end()) return lookup->second;
                    ensure(ensure,prev);
                    auto& terms=paths[prev];
                    if(sorted[prev]!=qi) {
                        sort(terms.begin(),terms.end(),[](auto a,auto b){return a.w>b.w;});
                        sorted[prev]=qi;
                    }
                    float incoming=graph.incoming_max[r*ne+o],best_path=0.f;
                    for(auto [mid,w]:terms) {
                        if(w*incoming<=best_path) break;
                        int row=r*ne+mid;
                        if(w*graph.outgoing_max[row]<=best_path) continue;
                        best_path=max(best_path,w*graph.weight(row,o));
                    }
                    endpoint_cache.emplace(key,best_path);
                    return best_path;
                };
                auto rank_objects=[&](int r,double floor) {
                    fill(survival.begin(),survival.end(),1.);
                    for(auto [p,confidence]:heads[r]) {
                        auto [prev,last]=prefixes[p];
                        if(!prev) {
                            ensure(ensure,p);
                            for(auto [o,w]:paths[p]) survival[o]*=1.-confidence*w;
                        } else {
                            // Maximal prefix product times maximal incoming
                            // edge to this object bounds any complete path.
                            double scale=confidence*(1.+2.e-7)*max_path[prev];
                            const auto* inc=graph.incoming_max.data()+last*ne;
                            for(int o=0;o<ne;o++) survival[o]*=1.-scale*inc[o];
                        }
                    }
                    candidates.clear();
                    for(int o=0;o<ne;o++) {
                        double upper=1.-survival[o];
                        if(upper+2.e-12>=floor) candidates.emplace_back(upper,o);
                    }
                    // The alternative exact kernel is faster for broad rows.
                    if(candidates.size()>48) {rank_head(r,false);return;}
                    sort(candidates.begin(),candidates.end(),greater<pair<double,int>>());
                    for(auto [upper,o]:candidates) {
                        if(best.size()==10 && upper+2.e-12<best.back().first) break;
                        double mass=0.;
                        for(auto [p,c]:heads[r]) mass-=log1p(-c*endpoint(p,o));
                        if(mass==0) continue;
                        double value=round((-expm1(-mass))*1.e12)/1.e12;
                        pair<double,int> item{value,-(r*ne+o)};
                        if(best.size()==10 && item<=best.back()) continue;
                        best.insert(lower_bound(best.begin(),best.end(),item,greater<pair<double,int>>()),item);
                        if(best.size()>10) best.pop_back();
                    }
                };
                if(!bounded) {
                    for(int r=0;r<nr;r++) rank_head(r,false);
                } else {
                    // Incumbent lower bound uses scores from the same or a
                    // strictly lower-weight graph. Exact one-hop terms are
                    // themselves lower bounds for full noisy-OR.
                    double floor=coarse_floor[qi];
                    if(floor<.05) {
                        for(int r=0;r<nr;r++) rank_head(r,true);
                        if(best.size()==10) floor=max(floor,best.back().first);
                        best.clear();
                    }
                    for(size_t j=1;j<prefixes.size();j++) {
                        auto [prev,r]=prefixes[j];
                        if(depth[j]==1) {
                            max_path[j]=graph.outgoing_max[r*ne+queries[qi][0]];
                        } else if(depth[j]==2) {
                            ensure(ensure,prev);
                            float ub=0;
                            for(auto [mid,w]:paths[prev]) ub=max(ub,w*graph.outgoing_max[r*ne+mid]);
                            max_path[j]=ub;
                        } else {
                            max_path[j]=max_path[prev]; // final edge cannot increase path weight
                        }
                    }
                    vector<pair<double,int>> order;
                    for(int r=0;r<nr;r++) {
                        double mass=0;
                        for(auto [p,c]:heads[r]) mass-=log1p(-c*max_path[p]);
                        double upper=-expm1(-mass);
                        if(upper+2.e-12>=floor) order.emplace_back(upper,r);
                    }
                    sort(order.begin(),order.end(),greater<pair<double,int>>());
                    for(auto [upper,r]:order) {
                        if(best.size()==10 && upper+2.e-12<best.back().first) break;
                        if(object_bound) rank_objects(r,best.size()==10?max(floor,best.back().first):floor);
                        else rank_head(r,false);
                    }
                    // Pruning certifies top-K; total positive support is not enumerated.
                    supported[qi]=-1;
                }
                for(size_t i=0;i<best.size();i++) {
                    ids[qi*10+i]=-best[i].second;scores[qi*10+i]=best[i].first;
                }
            }
        }
        double inference_s=elapsed(inference_start);
        if(resume) {
            fs::path partial=checkpoint.string()+".partial";
            ofstream save(partial,ios::binary|ios::trunc);
            size_t m=q1-q0;
            save.write(reinterpret_cast<const char*>(ids.data()+10*q0),10*m*sizeof(int));
            save.write(reinterpret_cast<const char*>(scores.data()+10*q0),10*m*sizeof(double));
            save.write(reinterpret_cast<const char*>(supported.data()+q0),m*sizeof(int));
            save.close();
            if(!save) throw runtime_error("failed to save snapshot");
            fs::rename(partial,checkpoint);
        }
        times<<ts<<" "<<q1-q0<<" "<<update_s<<" "<<inference_s<<endl;
        cerr<<"Scored cutoff "<<ts<<" queries "<<q1<<"/"<<queries.size()<<" in "<<inference_s<<"s"<<endl;
        q0=q1;
    }
    write_all(dir/"ids",ids);write_all(dir/"scores",scores);write_all(dir/"counts",supported);
}

int main(int argc,char** argv) {
    if(argc!=6 && argc!=7) return 2;
    fs::path dir=argv[1];
    int ne=stoi(argv[2]),nr=stoi(argv[3]),step=stoi(argv[4]);
    if(string(argv[5])=="stdin") {
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);
#endif
        ios::sync_with_stdio(false);
        cin.tie(nullptr);
    }
    auto start=chrono::steady_clock::now();
    auto facts=read_all<Fact>(dir/"facts");
    Graph graph(ne,nr,argv[5],facts);
    double graph_seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
    solve(dir,graph,step,graph_seconds);
    if(fs::exists(dir/"parity"/"keys")) solve(dir/"parity",graph,step,0.,true);
    if(argc==7) {
        // The same in-memory graph can serve the full split after profiling.
        cout<<"PROFILE_DONE"<<endl;
        string action;
        if(getline(cin,action) && action=="full") solve(argv[6],graph,step,0.);
    }
    return 0;
}
