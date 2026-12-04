/*************************************************************************
 * SCAMP-5 Marker TRACKING — live in-GUI, fixed IDs, GT overlay
 * Uses confirmed scamp5_draw_* signatures (row,col order).
 *************************************************************************/
#include <scamp5.hpp>
#include <scamp5_algorithm_morphology.hpp>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
using namespace SCAMP5_PE;

#define DREG_BYTES 8192
#define MAX_PIXELS 2048
#define MAX_MARKERS 80
#define CLUSTER_RADIUS 4
#define SCALE_X (640.0/256.0)
#define SCALE_Y (480.0/256.0)
#define MAX_MATCH_DIST 20.0
#define MAX_MISS 15
#define BIG 1e9
#define OFFSET_X 8.0
#define OFFSET_Y 0.5

volatile int threshold, erode_iter, show_gt;

struct Pixel{int col,row,cluster_id;};
struct Centroid{double col,row;int n_pixels;};
struct Track{int id;double col,row,init_col,init_row;int miss;bool alive;bool matched;};

static double gt_x[128][MAX_MARKERS];
static double gt_y[128][MAX_MARKERS];
static int    gt_count[128];

void load_ground_truth(){
    for(int f=0; f<128; f++){
        char path[256];
        snprintf(path,sizeof(path),
            "/home/priyanshu/datasets/marker_markerless/Marker-Markerless-Transition/dataset/marker_shift/%04d.txt", f);
        FILE* fp=fopen(path,"r");
        gt_count[f]=0;
        if(!fp) continue;
        double rx,ry,dx,dy;
        while(gt_count[f]<MAX_MARKERS && fscanf(fp,"%lf %lf %lf %lf",&rx,&ry,&dx,&dy)==4){
            gt_x[f][gt_count[f]] = (rx+dx) * 256.0/640.0;
            gt_y[f][gt_count[f]] = (ry+dy) * 256.0/480.0;
            gt_count[f]++;
        }
        fclose(fp);
    }
    printf("Loaded ground truth for 128 frames.\n"); fflush(stdout);
}

int main(){
    vs_sim::config("server_ip","127.0.0.1");
    vs_sim::config("server_port","27715");
    vs_init();
    vs_sim::enable_keyboard_control();
    vs_sim::reset_model(3);
    vs_gui_set_info(VS_M0_PROJECT_INFO_STRING);

    load_ground_truth();

    auto d_in   = vs_gui_add_display("Input", 0, 0);
    auto d_thr  = vs_gui_add_display("Threshold", 0, 1);
    auto d_ero  = vs_gui_add_display("Eroded", 1, 0);
    auto d_trk  = vs_gui_add_display("Tracks + GT", 1, 1);
    vs_gui_add_slider("threshold:", 30, 200, 128, &threshold);
    vs_gui_add_slider("erode iter:", 0, 3, 1, &erode_iter);
    vs_gui_add_slider("show GT:", 0, 1, 1, &show_gt);

    static scamp5_algorithm::morphology morph(R6,R5,R7,R9,R10);

    FILE* csv=fopen("/home/priyanshu/scamp5_results/tracks_bw.csv","w");
    if(!csv){
        int rc=system("mkdir -p /home/priyanshu/scamp5_results"); (void)rc;
        csv=fopen("/home/priyanshu/scamp5_results/tracks_bw.csv","w");
    }
    if(csv) fprintf(csv,"frame,track_id,col,row,shift_x,shift_y,status\n");

    static uint8_t dreg[DREG_BYTES];
    static Pixel pix[MAX_PIXELS];
    static Centroid cen[MAX_MARKERS];
    std::vector<Track> tracks; int next_id=0, frame_no=0;

    printf("=== Marker TRACKING (live GUI, fixed IDs, GT overlay) ===\n"); fflush(stdout);

    while(1){
        vs_frame_loop_control();

        // ===== CHIP DETECTION =====
        scamp5_kernel_begin(); get_image(A,F); scamp5_kernel_end();
        scamp5_in(F,threshold);
        scamp5_kernel_begin(); sub(B,A,F); where(B); MOV(R5,FLAG); all(); scamp5_kernel_end();
        if(erode_iter>0) morph.erosion(erode_iter);
        else{scamp5_kernel_begin(); MOV(R6,R5); scamp5_kernel_end();}

        memset(dreg,0,sizeof(dreg));
        scamp5_scan_dreg(R6,dreg,0,255);
        int np=0;
        for(int r=0;r<256&&np<MAX_PIXELS;r++){int o=r*32;
            for(int bi=0;bi<32&&np<MAX_PIXELS;bi++){uint8_t b=dreg[o+bi];if(!b)continue;
                for(int k=0;k<8&&np<MAX_PIXELS;k++)if(b&(1<<k)){
                    pix[np].col=bi*8+k;pix[np].row=r;pix[np].cluster_id=-1;np++;}}}
        int nc=0;
        for(int i=0;i<np;i++){if(pix[i].cluster_id!=-1)continue;pix[i].cluster_id=nc;bool ch=true;
            while(ch){ch=false;for(int j=0;j<np;j++){if(pix[j].cluster_id==nc)continue;
                for(int k=0;k<np;k++){if(pix[k].cluster_id!=nc)continue;
                    int dc=pix[j].col-pix[k].col,dr=pix[j].row-pix[k].row;
                    if(dc<0)dc=-dc;if(dr<0)dr=-dr;
                    if(dc<=CLUSTER_RADIUS&&dr<=CLUSTER_RADIUS){pix[j].cluster_id=nc;ch=true;break;}}}}
            nc++;if(nc>=MAX_MARKERS)break;}
        for(int c=0;c<nc;c++){cen[c].col=0;cen[c].row=0;cen[c].n_pixels=0;}
        for(int i=0;i<np;i++){int c=pix[i].cluster_id;if(c>=0&&c<MAX_MARKERS){
            cen[c].col+=pix[i].col;cen[c].row+=pix[i].row;cen[c].n_pixels++;}}
        for(int c=0;c<nc;c++)if(cen[c].n_pixels>0){cen[c].col/=cen[c].n_pixels;cen[c].row/=cen[c].n_pixels;}

        // ===== TRACKING =====
        for(auto&t:tracks) t.matched=false;
        std::vector<bool> det_used(nc,false);
        if(frame_no==0){
            for(int c=0;c<nc;c++){Track t;t.id=next_id++;t.col=cen[c].col;t.row=cen[c].row;
                t.init_col=t.col;t.init_row=t.row;t.miss=0;t.alive=true;t.matched=true;
                tracks.push_back(t);det_used[c]=true;}
        }else{
            int nt=tracks.size();
            std::vector<std::vector<double>> cost(nt,std::vector<double>(nc,BIG));
            for(int i=0;i<nt;i++){if(!tracks[i].alive)continue;
                for(int c=0;c<nc;c++){double dx=tracks[i].col-cen[c].col,dy=tracks[i].row-cen[c].row;
                    double d=sqrt(dx*dx+dy*dy);if(d<=MAX_MATCH_DIST)cost[i][c]=d;}}
            std::vector<bool> tru(nt,false);
            while(true){double best=BIG;int bi=-1,bc=-1;
                for(int i=0;i<nt;i++){if(tru[i]||!tracks[i].alive)continue;
                    for(int c=0;c<nc;c++){if(det_used[c])continue;
                        if(cost[i][c]<best){best=cost[i][c];bi=i;bc=c;}}}
                if(bi<0||best>=BIG)break;
                tracks[bi].col=cen[bc].col;tracks[bi].row=cen[bc].row;
                tracks[bi].miss=0;tracks[bi].matched=true;tru[bi]=true;det_used[bc]=true;}
            for(int i=0;i<nt;i++)if(tracks[i].alive&&!tru[i]){
                tracks[i].miss++;if(tracks[i].miss>MAX_MISS)tracks[i].alive=false;}
            for(int c=0;c<nc;c++)if(!det_used[c]){Track t;t.id=next_id++;
                t.col=cen[c].col;t.row=cen[c].row;t.init_col=t.col;t.init_row=t.row;
                t.miss=0;t.alive=true;t.matched=true;tracks.push_back(t);}
        }

        // ===== CSV =====
        int tracked=0,coasting=0;
        if(csv)for(auto&t:tracks){if(!t.alive)continue;
            int status=t.matched?0:1;
            if(t.matched)tracked++;else coasting++;
            double sx=(t.col-t.init_col)*SCALE_X, sy=(t.row-t.init_row)*SCALE_Y;
            fprintf(csv,"%d,%d,%.2f,%.2f,%.2f,%.2f,%d\n",
                frame_no,t.id,t.col*SCALE_X,t.row*SCALE_Y,sx,sy,status);}

        // ===== GT accuracy (this frame) =====
        double gt_err_sum=0; int gt_matched=0;
        if(frame_no<128){
            for(auto&t:tracks){ if(!t.alive||!t.matched) continue;
                double best=BIG;
                for(int g=0; g<gt_count[frame_no]; g++){
                    double dx=(t.col-OFFSET_X)-gt_x[frame_no][g];
                    double dy=(t.row-OFFSET_Y)-gt_y[frame_no][g];
                    double d=sqrt(dx*dx+dy*dy); if(d<best) best=d; }
                if(best<8.0){ gt_err_sum+=best; gt_matched++; }
            }
        }
        double gt_err = gt_matched? gt_err_sum/gt_matched : 0;

        // ===== LIVE IN-GUI DRAWING: overlay GT crosses onto R6 =====
        if(vs_gui_is_on()){
            // Draw GT crosses directly into R6 (which is prominently displayed)
            // R6 already has the detected markers; we ADD GT crosses on top.
            scamp5_kernel_begin(); MOV(R12, R6); scamp5_kernel_end();
            scamp5_draw_begin(R12);
            if(show_gt && frame_no<128){
                for(int g=0; g<gt_count[frame_no]; g++){
                    int c=(int)(gt_x[frame_no][g]+OFFSET_X);
                    int r=(int)(gt_y[frame_no][g]+OFFSET_Y);
                    if(c<4)c=4; if(c>251)c=251;
                    if(r<4)r=4; if(r>251)r=251;
                    // Draw a cross for each GT marker
                    scamp5_draw_line(r-3, c, r+3, c);
                    scamp5_draw_line(r, c-3, r, c+3);
                }
            }
            scamp5_draw_end();

            scamp5_output_image(A,  d_in);
            scamp5_output_image(R5, d_thr);
            scamp5_output_image(R12, d_ero);
            scamp5_output_image(R12, d_trk);
        }

        printf("Frame %d: %d det -> %d tracked, %d coasting | GTerr=%.2fpx (%d) | IDs=%d\n",
            frame_no, nc, tracked, coasting, gt_err, gt_matched, next_id);
        fflush(stdout);

        frame_no++;
        if(frame_no>=128){
            printf("\n=== Done. tracks_bw.csv | %d total IDs (ideal ~48) ===\n", next_id);
            fflush(stdout);
            if(csv) fclose(csv);
            break;
        }
    }
    return 0;
}
