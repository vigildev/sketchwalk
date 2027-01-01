#include "minilm.hpp"
#include <cstdio>
#include <chrono>
int main(int c,char**v){FILE*f=fopen("model.bin","rb");fseek(f,0,2);std::vector<uint8_t>d(ftell(f));rewind(f);fread(d.data(),1,d.size(),f);MiniLM m(d);
 std::string s;int ch;std::vector<float>o(384);FILE*w=fopen(v[1],"wb");auto t=std::chrono::steady_clock::now();int n=0;while((ch=getchar())!=EOF){if(ch!=0){s+=char(ch);continue;}m.encode(s,o.data());fwrite(o.data(),4,384,w);s.clear();n++;}
 fprintf(stderr,"%d texts %.2f ms each\n",n,std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()*1000/n);}
