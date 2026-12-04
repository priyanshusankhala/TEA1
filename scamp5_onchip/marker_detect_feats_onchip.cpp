#include <scamp5.hpp>
#include <scamp5_algorithm_morphology.hpp>
#include <template_functions/scamp5_template_blob_scan.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

using namespace SCAMP5_PE;

#define MAX_MARKERS 80
#define BLUR_PASSES 6
#define FLOOD_ITERS 10

volatile int threshold;
volatile int erode_iter;

int main(int argc, char** argv){
    const char* port = (argc > 1) ? argv[1] : "27715";
    int start_frame  = (argc > 2) ? atoi(argv[2]) : 0;
    int end_frame    = (argc > 3) ? atoi(argv[3]) : 128;
    const char* out_path = (argc > 4) ? argv[4] : "/home/priyanshu/scamp5_results/feats_centroids_onchip.csv";

    vs_sim::config("server_ip", "127.0.0.1");
    vs_sim::config("server_port", port);

    vs_init();
    vs_sim::enable_keyboard_control();
    vs_sim::reset_model(3);
    vs_gui_set_info(VS_M0_PROJECT_INFO_STRING);

    auto display_boxes = vs_gui_add_display("On-Array Marker AABBs", 0, 0);

    vs_gui_add_slider("threshold:",  20, 150, 58, &threshold);
    vs_gui_add_slider("erode iter:",  0,   3,  0, &erode_iter);

    static scamp5_algorithm::morphology morph(R6, R5, R7, R9, R10);

    FILE* csv = fopen(out_path, "w");
    if(csv == NULL){
        int rc = system("mkdir -p /home/priyanshu/scamp5_results");
        (void)rc;
        csv = fopen(out_path, "w");
    }
    if(csv){
        fprintf(csv, "frame,marker_id,col,row,bbox_w,bbox_h\n");
        fflush(csv);
    }

    int frame_no = 0;
    printf("=== FEATS On-Array scan_blobs | port=%s frames=[%d..%d) -> %s ===\n",
           port, start_frame, end_frame, out_path);
    fflush(stdout);

    uint8_t aabb_buf[MAX_MARKERS * 4];
    vs_vec_aabb_t active_roi = {36, 4, 219, 251};

    while(1){
        vs_frame_loop_control();

        // Fast-forward skipped frames if resuming from start_frame > 0
        if(frame_no < start_frame){
            frame_no++;
            continue;
        }

        // 1. Capture frame on PE array
        scamp5_kernel_begin();
            get_image(A, F);
            mov(C, A);
        scamp5_kernel_end();

        // 2. On-array Top-Hat background subtraction: D = blur(A) - A
        scamp5_diffuse(C, BLUR_PASSES);
        scamp5_kernel_begin();
            sub(D, C, A);
        scamp5_kernel_end();

        // 3. Parallel thresholding across 256x256 PEs -> R5
        scamp5_in(F, threshold);
        scamp5_kernel_begin();
            sub(B, D, F);
            where(B);
            MOV(R5, FLAG);
            all();
        scamp5_kernel_end();

        // 4. Mask active 256x192 region (rows 32..223) on-array
        scamp5_load_rect(R7, active_roi);
        scamp5_kernel_begin();
            AND(R5, R5, R7);
        scamp5_kernel_end();

        // 5. Optional on-array erosion (0 by default so ~3x3 markers are not lost)
        if(erode_iter > 0){
            morph.erosion(erode_iter);
        } else {
            scamp5_kernel_begin();
                MOV(R6, R5);
            scamp5_kernel_end();
        }

        // 6. On-array blob isolation + 4-byte AABB readout (NO full mask readout)
        memset(aabb_buf, 0, sizeof(aabb_buf));
        int n_clusters = (int)scamp5_template::scan_blobs<R6, R7, R8, FLOOD_ITERS>(
            aabb_buf, MAX_MARKERS
        );

        // 7. Write centroids and FLUSH immediately every frame so progress is never lost
        if(csv){
            for(int c = 0; c < n_clusters; c++){
                uint8_t r0 = aabb_buf[4 * c + 0];
                uint8_t c0 = aabb_buf[4 * c + 1];
                uint8_t r1 = aabb_buf[4 * c + 2];
                uint8_t c1 = aabb_buf[4 * c + 3];

                double col = 0.5 * ((double)c0 + (double)c1);
                double row = 0.5 * ((double)r0 + (double)r1);
                int w      = (int)c1 - (int)c0 + 1;
                int h      = (int)r1 - (int)r0 + 1;

                fprintf(csv, "%d,%d,%.2f,%.2f,%d,%d\n",
                        frame_no, c, col, row, w, h);
            }
            fflush(csv);
        }

        printf("Frame %d/%d: %d markers saved to CSV (thr=%d, erode=%d)\n",
               frame_no, end_frame - 1, n_clusters, threshold, erode_iter);
        fflush(stdout);

        if(vs_gui_is_on() && n_clusters > 0){
            scamp5_display_boundingbox(display_boxes, aabb_buf, n_clusters);
        }

        frame_no++;
        if(frame_no >= end_frame){
            printf("\n=== Done (%d..%d). Saved: %s ===\n", start_frame, end_frame - 1, out_path);
            fflush(stdout);
            if(csv) fclose(csv);
            break;
        }
    }
    return 0;
}
