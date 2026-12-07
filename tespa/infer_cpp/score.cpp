// Reuse the tested CSR representation and joint top-ten search. The published
// evaluation refreshes historical edge weights recursively between test days.
#define main compiled_joint_entry
#include "projection.cpp"
#undef main
#include <sstream>

using Body = vector<int>;
using Rule = pair<Body,float>;
using AnswerGroup = pair<pair<int,int>,vector<int>>;

vector<vector<Rule>> rules_for(const fs::path& file,int relation_count) {
    vector<vector<Rule>> heads(relation_count);
    ifstream f(file);
    int head,len;
    float confidence;
    while (f>>head>>confidence>>len) {
        Body body(len);
        for (int& r:body) f>>r;
        heads.at(head).emplace_back(move(body),confidence);
    }
    return heads;
}

vector<float> rank_scores(const Graph& graph,int s,const vector<Rule>& rules) {
    const int n=graph.ne;
    map<Body,vector<Edge>> paths;
    paths[{}]={{s,1.f}};
    vector<float> work(n,0.f),product(n,1.f);
    vector<int> touched;
    for(const auto& rule:rules) {
        Body prefix;
        for(int r:rule.first) {
            auto& prev=paths.at(prefix);
            prefix.push_back(r);
            if(paths.count(prefix)) continue;
            auto& current=paths[prefix];
            for(auto [mid, start]:prev) {
                const size_t row=size_t(r)*n+mid;
                for(size_t i=graph.offsets[row];i<graph.offsets[row+1];i++) {
                    auto [o,w]=graph.edges[i];
                    const float v=start*w;
                    if(v>work[o]) {
                        if(work[o]==0.f) touched.push_back(o);
                        work[o]=v;
                    }
                }
            }
            for(int o:touched) { current.push_back({o,work[o]});work[o]=0.f; }
            touched.clear();
        }
        for(auto [o,w]:paths.at(prefix)) {
            const float weighted=rule.second*w;
            product[o]*=(1.f-weighted);
        }
    }
    for(float& score:product) score=1.f-score;
    return product;
}

int main(int argc,char** argv) {
    if(argc!=6) return 2;
    const fs::path dir=argv[1];
    const int ne=stoi(argv[2]), nr=stoi(argv[3]);
    const string split=argv[4], mode=argv[5];
    const auto facts=read_all<Fact>(dir/"facts");
    const auto gold=read_all<Fact>(dir/(split+"_facts"));
    const auto heads=rules_for(dir/"rules",2*nr);
    map<int,map<pair<int,int>,vector<int>>> groups;
    for(auto [s,r,o,t]:gold) {
        groups[t][{s,r}].push_back(o);
        groups[t][{o,r+nr}].push_back(s);
    }
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
#endif
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Graph graph(ne,nr,"stdin",facts);
    int threads=getenv("INFER_PROJECTION_THREADS")?stoi(getenv("INFER_PROJECTION_THREADS")):4;
    for(const auto& [t, truths]:groups) {
        fs::path day=dir/(split+"_"+mode)/to_string(t);
        fs::create_directories(day);
        graph.set_time(t,1);
        if(mode=="native") {
            if(!fs::exists(day/"ranks.bin")) {
                vector<AnswerGroup> jobs(truths.begin(),truths.end());
                vector<vector<array<int,5>>> ranks(jobs.size());
                #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
                for(int i=0;i<int(jobs.size());++i) {
                    const auto& [key,answers]=jobs[i];
                    const auto [s,r]=key;
                    auto score=rank_scores(graph,s,heads[r]);
                    auto filter_answers=answers;
                    sort(filter_answers.begin(),filter_answers.end());
                    filter_answers.erase(unique(filter_answers.begin(),filter_answers.end()),filter_answers.end());
                    for(int o:answers) {
                        const float target=score[o];
                        int rank=0;
                        if(target>0.f) {
                            rank=1+count_if(score.begin(),score.end(),[=](float x){return x>target;});
                            for(int other:filter_answers) if(score[other]>target) --rank;
                        }
                        ranks[i].push_back({s,r,o,t,rank});
                    }
                    if(i==0 && t==groups.begin()->first) write_all(day/"first_scores.bin",score);
                }
                vector<array<int,5>> result;
                for(const auto& batch:ranks) result.insert(result.end(),batch.begin(),batch.end());
                write_all(day/"ranks.partial",result);
                fs::rename(day/"ranks.partial",day/"ranks.bin");
            }
        } else if(mode=="joint") {
            if(!fs::exists(day/"done")) {
                vector<array<int,2>> keys;
                for(const auto& [key,answers]:truths) {
                    if(key.second<nr && (keys.empty()||keys.back()[0]!=key.first))
                        keys.push_back({key.first,t});
                }
                write_all(day/"keys",keys);
                // solve() refreshes with the same historical base (idempotent within this day).
                ifstream records(dir/"rules"); ofstream forward(day/"rules");
                string line;
                while(getline(records,line)) if(stoi(line)<nr) forward<<line<<"\n";
                forward.close();
                solve(day,graph,1,0.);
                ofstream done(day/"done"); done<<"ok\n";
            }
        } else throw runtime_error("unknown mode");
        // The author's gl variable is read from the previously updated matrix.
        for(auto& history:graph.history) history.neural=graph.edges[history.edge].w;
        cerr<<split<<" "<<mode<<" t="<<t<<" completed"<<endl;
    }
}
