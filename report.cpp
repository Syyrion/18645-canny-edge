#include "canny_pipeline.h"
#include <opencv2/opencv.hpp>
#include <omp.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <chrono>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <string>
#include <algorithm>

using Clock = std::chrono::steady_clock;
struct Sample {
    Clock::time_point time;
    unsigned long long nr, enabled, running, cycles, ins;
};
static Sample samples[6];
static int leader = -1, member = -1;
static void counters() {
    perf_event_attr a{};
    a.size = sizeof(a);
    a.type = PERF_TYPE_HARDWARE;
    a.exclude_kernel = a.exclude_hv = 1;
    a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    a.config = PERF_COUNT_HW_CPU_CYCLES;
    a.disabled = 1;
    leader = syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    if (leader >= 0) {
        a.disabled = 0;
        a.config = PERF_COUNT_HW_INSTRUCTIONS;
        member = syscall(SYS_perf_event_open, &a, 0, -1, leader, 0);
    }
    if (member < 0 || ioctl(leader, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) < 0)
        throw std::runtime_error(std::string("perf_event_open/enable: ") + strerror(errno) +
                                 ". Rerun with --no-counters for timing only.");
}
void report_mark(int i) {
    auto &s = samples[i];
    s.time = Clock::now();
    if (leader < 0) return;
    unsigned long long data[5];
    if (read(leader, data, sizeof(data)) != sizeof(data) || data[0] != 2)
        throw std::runtime_error("Invalid perf group read");
    s.enabled=data[1]; s.running=data[2]; s.cycles=data[3]; s.ins=data[4];
}

static void save(const std::string &name, const cv::Mat &m) {
    if (!cv::imwrite(name+".png", m)) throw std::runtime_error("Cannot write "+name);
}
static void figures(std::string base, const cv::Mat &gray, const cv::Mat *out) {
    save(base+"-gray",gray);
    save(base+"-ours",out[0]);
    save(base+"-matched",out[1]);
    save(base+"-direct",out[2]);
    cv::Mat ink, overlay;
    cv::bitwise_not(out[0],ink);
    save(base+"-ink",ink);
    cv::cvtColor(gray,overlay,cv::COLOR_GRAY2BGR);
    overlay.setTo(cv::Scalar(0,165,255),out[0]);
    save(base+"-overlay",overlay);
    cv::Mat paper;
    cv::cvtColor(ink,paper,cv::COLOR_GRAY2BGR);
    paper.setTo(cv::Scalar(180,100,0),out[0] & ~out[2]);
    paper.setTo(cv::Scalar(0,85,213),out[2] & ~out[0]);
    save(base+"-difference",paper);
    // Native-resolution detail keeps one-pixel edges visible in print.
    int w=std::min(640,gray.cols), h=std::min(480,gray.rows);
    cv::Rect roi((gray.cols-w)/2,(gray.rows-h)/2,w,h);
    cv::Mat panel(h+62,3*w+48,CV_8UC3,cv::Scalar::all(255));
    const char *labels[]={"Input","Ours","OpenCV direct"};
    cv::Mat direct;
    cv::bitwise_not(out[2],direct);
    cv::Mat tiles[]={gray,ink,direct};
    for (int k=0;k<3;++k) {
        int x=12+k*(w+12);
        cv::putText(panel,labels[k],cv::Point(x,32),cv::FONT_HERSHEY_SIMPLEX,
                    .78,cv::Scalar(48,42,32),2,cv::LINE_AA);
        cv::Mat dst=panel(cv::Rect(x,50,w,h));
        cv::cvtColor(tiles[k](roi),dst,cv::COLOR_GRAY2BGR);
    }
    save(base+"-detail",panel);
}

int main(int argc,char **argv) try {
    if(argc<8) throw std::runtime_error("report_driver method threads trials counters figures prefix image...");
    int method=std::stoi(argv[1]), threads=std::stoi(argv[2]), trials=std::stoi(argv[3]);
    bool count=std::stoi(argv[4]), images=std::stoi(argv[5]);
    if(method<0||method>2||threads<1||trials<1||(count&&threads!=1))
        throw std::runtime_error("Invalid report settings");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    cv::setNumThreads(threads);
    if(count) counters();
    const char *names[]={"ours","matched","direct"};
    const char *stages[][5]={{"gradient","nonmax","hysteresis","output",""},
                              {"gaussian","sobel_x","sobel_y","convert","canny_from_gradients"},
                              {"","","","",""}};
    std::cerr<<"OpenCV "<<CV_VERSION<<" method="<<names[method]<<" threads="<<threads<<"\n";
    for(int f=7;f<argc;++f) {
        std::string path=argv[f], id=path.substr(path.find_last_of('/')+1);
        cv::Mat g=cv::imread(path,cv::IMREAD_GRAYSCALE);
        if(g.empty()) throw std::runtime_error("Cannot decode "+path);
        CannyWorkspace ws(g.size(),threads);
        cv::Mat out[3], blur,fx,fy,dx,dy;
        cv::Mat k(1,3,CV_32F);
        k.at<float>(0,0)=k.at<float>(0,2)=.25f; k.at<float>(0,1)=.5f;
        auto run=[&](int m){
            if(m==0){ws.run(g,40,90,out[0],true);return;}
            report_mark(0);
            if(m==2){cv::Canny(g,out[2],40,90,3,false);report_mark(1);return;}
            cv::sepFilter2D(g,blur,CV_32F,k,k,cv::Point(-1,-1),0,cv::BORDER_REPLICATE);
            report_mark(1);
            cv::Sobel(blur,fx,CV_32F,1,0,3,1,0,cv::BORDER_REPLICATE);
            report_mark(2);
            cv::Sobel(blur,fy,CV_32F,0,1,3,1,0,cv::BORDER_REPLICATE);
            report_mark(3);
            fx.convertTo(dx,CV_16S); fy.convertTo(dy,CV_16S);
            report_mark(4);
            cv::Canny(dx,dy,out[1],40,90,false);
            report_mark(5);
        };
        run(method); run(method);
        int last=method==0?4:method==1?5:1;
        for(int t=1;t<=trials;++t){
            run(method);
            auto emit=[&](const char *stage,int a,int b,int work){
                auto &x=samples[a], &y=samples[b];
                std::cout<<id<<'\t'<<g.cols<<'\t'<<g.rows<<'\t'<<threads<<'\t'<<t<<'\t'
                         <<names[method]<<'\t'<<stage<<'\t'<<std::setprecision(12)
                         <<std::chrono::duration<double,std::milli>(y.time-x.time).count()<<'\t';
                if(count && y.running>x.running && y.enabled-x.enabled==y.running-x.running){
                    auto c=y.cycles-x.cycles, n=y.ins-x.ins;
                    std::cout<<n<<'\t'<<c<<'\t'<<double(n)/c<<'\t';
                } else {
                    if(count) std::cerr<<"Counter scheduling gap "<<id<<" "<<stage<<" trial "<<t<<"\n";
                    std::cout<<"NA\tNA\tNA\t";
                }
                if(work) std::cout<<g.total()*work;
                else std::cout<<"NA";
                std::cout<<'\n';
            };
            emit("total",0,last,method==2?0:16);
            if(method!=2) for(int j=0;j<last;++j)
                emit(stages[method][j],j,j+1,j==0?(method==0?16:8):0);
            if(method==1) emit("gradient",0,4,16);
        }
        std::cout.flush();
        // Validate after all trials so competing worker pools do not run between trials.
        if(method==0||images){
            if(method!=0) run(0);
            if(method!=1) run(1);
            if(cv::countNonZero(out[0]!=out[1])) throw std::runtime_error("Matched mismatch "+id);
            std::cerr<<id<<" matched PASS\n";
            if(images){
                if(method!=2) run(2);
                std::cerr<<id<<" direct differing pixels "<<cv::countNonZero(out[0]!=out[2])<<" / "<<g.total()<<"\n";
                figures(std::string(argv[6])+"/"+id.substr(0,id.find_last_of('.')),g,out);
            }
        }
    }
    return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
