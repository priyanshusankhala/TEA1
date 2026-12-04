/*************************************************************************
 * SCAMP-5 Marker Detection with THINNING (host-side skeletonization)
 * instead of regular erosion.
 * Chip: threshold -> scan_dreg. Host: thinning -> cluster -> centroids.
 * Works for both B/W and RGB datasets (set source in sim_config.json).
 *************************************************************************/
#include <scamp5.hpp>
#include <stdio.h>
#include <string.h>
#include <vector>
#include "k3m_thinning.hpp"

using namespace SCAMP5_PE;

#define DREG_BYTES 8192
#define MAX_PIXELS 4096
#define MAX_MARKERS 80
#define CLUSTER_RADIUS 4
#define SCALE_X (640.0/256.0)
#define SCALE_Y (480.0/256.0)

volatile int threshold;

struct Pixel   { int col, row; int cluster_id; };
struct Centroid{ double col, row; int n_pixels; };

int main(){
    vs_sim::config("server_ip","127.0.0.1");
    vs_sim::config("server_port","27715");
    vs_init();
    vs_sim::enable_keyboard_control();
    vs_sim::reset_model(3);
    vs_gui_set_info(VS_M0_PROJECT_INFO_STRING);

    auto disp_in  = vs_gui_add_display("Input", 0, 0);
    auto disp_thr = vs_gui_add_display("Threshold", 0, 1);
    auto disp_skel= vs_gui_add_display("Skeleton", 1, 0);
    auto slider   = vs_gui_add_slider("threshold:", 30, 200, 128, &threshold);

    FILE* csv = fopen("/home/priyanshu/scamp5_results/marker_centroids_thinning.csv","w");
    if(!csv){ system("mkdir -p /home/priyanshu/scamp5_results");
        csv=fopen("/home/priyanshu/scamp5_results/marker_centroids_thinning.csv","w"); }
    if(csv) fprintf(csv,"frame,marker_id,col,row,n_pixels\n");

    int frame_no=0;
    printf("=== Marker Detection with THINNING ===\n"); fflush(stdout);

    static uint8_t dreg_bitmap[DREG_BYTES];
    static Pixel pixels[MAX_PIXELS];
    static Centroid centroids[MAX_MARKERS];
    std::vector<uint8_t> bin(256*256);

    while(1){
        vs_frame_loop_control();

        scamp5_kernel_begin();
            get_image(A, F);
        scamp5_kernel_end();
        scamp5_in(F, threshold);
        scamp5_kernel_begin();
            sub(B, A, F);
            where(B);
            MOV(R5, FLAG);
            all();
        scamp5_kernel_end();

        // Read thresholded binary (R5) to host
        memset(dreg_bitmap,0,sizeof(dreg_bitmap));
        scamp5_scan_dreg(R5, dreg_bitmap, 0, 255);

        // Unpack bitmap -> bin grid
        std::fill(bin.begin(), bin.end(), 0);
        for(int row=0; row<256; row++){
            int off=row*32;
            for(int bidx=0; bidx<32; bidx++){
                uint8_t bb=dreg_bitmap[off+bidx];
                if(!bb) continue;
                for(int bit=0; bit<8; bit++)
                    if(bb&(1<<bit)) bin[row*256 + bidx*8+bit]=1;
            }
        }

        // === THINNING instead of erosion ===
        thin_image(bin, 256);

        // Collect skeleton pixels
        int n_pixels=0;
        for(int row=0; row<256 && n_pixels<MAX_PIXELS; row++)
            for(int col=0; col<256 && n_pixels<MAX_PIXELS; col++)
                if(bin[row*256+col]){
                    pixels[n_pixels].col=col; pixels[n_pixels].row=row;
                    pixels[n_pixels].cluster_id=-1; n_pixels++;
                }

        // Cluster (same BFS as v18)
        int n_clusters=0;
        for(int i=0;i<n_pixels;i++){
            if(pixels[i].cluster_id!=-1) continue;
            pixels[i].cluster_id=n_clusters;
            bool ch=true;
            while(ch){ ch=false;
                for(int j=0;j<n_pixels;j++){
                    if(pixels[j].cluster_id==n_clusters) continue;
                    for(int k=0;k<n_pixels;k++){
                        if(pixels[k].cluster_id!=n_clusters) continue;
                        int dc=pixels[j].col-pixels[k].col;
                        int dr=pixels[j].row-pixels[k].row;
                        if(dc<0)dc=-dc; if(dr<0)dr=-dr;
                        if(dc<=CLUSTER_RADIUS&&dr<=CLUSTER_RADIUS){
                            pixels[j].cluster_id=n_clusters; ch=true; break; }
                    }
                }
            }
            n_clusters++; if(n_clusters>=MAX_MARKERS) break;
        }

        for(int c=0;c<n_clusters;c++){centroids[c].col=0;centroids[c].row=0;centroids[c].n_pixels=0;}
        for(int i=0;i<n_pixels;i++){int c=pixels[i].cluster_id;
            if(c>=0&&c<MAX_MARKERS){centroids[c].col+=pixels[i].col;
                centroids[c].row+=pixels[i].row; centroids[c].n_pixels++;}}
        for(int c=0;c<n_clusters;c++) if(centroids[c].n_pixels>0){
            centroids[c].col/=centroids[c].n_pixels;
            centroids[c].row/=centroids[c].n_pixels;}

        if(csv) for(int c=0;c<n_clusters;c++)
            fprintf(csv,"%d,%d,%.2f,%.2f,%d\n", frame_no, c,
                    centroids[c].col*SCALE_X, centroids[c].row*SCALE_Y,
                    centroids[c].n_pixels);

        printf("Frame %d: %d skel-pixels -> %d markers (threshold=%d)\n",
               frame_no, n_pixels, n_clusters, threshold); fflush(stdout);

        if(vs_gui_is_on()){
            scamp5_output_image(A, disp_in);
            scamp5_output_image(R5, disp_thr);
            scamp5_output_image(R5, disp_skel);
        }

        frame_no++;
        if(frame_no>=128){ printf("\n=== Done. CSV saved ===\n"); fflush(stdout);
            if(csv) fclose(csv); break; }
    }
    return 0;
}
