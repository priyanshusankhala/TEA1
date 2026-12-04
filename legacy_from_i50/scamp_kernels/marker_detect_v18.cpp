/*************************************************************************
 * SCAMP-5 Marker Detection v18 — DEFINITIVE solution
 * 
 * Key insights from screenshots:
 *   1. Erode=2 destroys deformed bottom-row markers (Pac-Man shapes)
 *   2. R6 visual showed 48 dots but actually had only ~25 due to losses
 *   3. scan_dreg works correctly when DREG actually has the data
 * 
 * Strategy:
 *   1. Threshold → R5 (full ~5x5 markers, all 48 present)
 *   2. Erode ONCE → R6 (each marker becomes ~3x3, NO marker lost)
 *   3. scan_dreg reads R6 reliably as bitmap
 *   4. C++ connected components clustering → 48 centroids
 * 
 * NO Python. NO host post-processing beyond bit reading & clustering.
 *************************************************************************/

#include <scamp5.hpp>
#include <scamp5_algorithm_morphology.hpp>
#include <stdio.h>
#include <string.h>

using namespace SCAMP5_PE;

#define DREG_BYTES 8192   // 256x256 / 8 = 8192 bytes
#define MAX_PIXELS 2048
#define MAX_MARKERS 80
#define CLUSTER_RADIUS 4   // pixels within this distance = same marker

volatile int threshold;
volatile int erode_iter;

struct Pixel {
    int col, row;
    int cluster_id;
};

struct Centroid {
    double col, row;
    int n_pixels;
};

int main(){
    vs_sim::config("server_ip","127.0.0.1");
    vs_sim::config("server_port","27715");
    
    vs_init();
    vs_sim::enable_keyboard_control();
    vs_sim::reset_model(3);
    vs_gui_set_info(VS_M0_PROJECT_INFO_STRING);

    auto display_input    = vs_gui_add_display("Input",            0, 0);
    auto display_threshold = vs_gui_add_display("R5: Threshold",   0, 1);
    auto display_eroded   = vs_gui_add_display("R6: Eroded x1",    1, 0);
    auto display_dots     = vs_gui_add_display("R6: Markers",      1, 1);
    
    auto slider_threshold = vs_gui_add_slider("threshold:", 30, 200, 100, &threshold);
    auto slider_erode = vs_gui_add_slider("erode iter:", 0, 3, 1, &erode_iter);

    static scamp5_algorithm::morphology morph(R6, R5, R7, R9, R10);

    FILE* csv = fopen("/home/priyanshu/scamp5_results/marker_centroids_v18.csv", "w");
    if(csv == NULL){
        system("mkdir -p /home/priyanshu/scamp5_results");
        csv = fopen("/home/priyanshu/scamp5_results/marker_centroids_v18.csv", "w");
    }
    if(csv) fprintf(csv, "frame,marker_id,col,row,n_pixels\n");
    
    int frame_no = 0;
    
    printf("=== Marker Detection v18 (DEFINITIVE) ===\n");
    printf("Erode 1x + scan_dreg + C++ clustering\n");
    fflush(stdout);
    
    static uint8_t dreg_bitmap[DREG_BYTES];
    static Pixel pixels[MAX_PIXELS];
    static Centroid centroids[MAX_MARKERS];
    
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

        // Erode just once (preserves deformed markers)
        if(erode_iter > 0){
            morph.erosion(erode_iter);
        } else {
            scamp5_kernel_begin();
                MOV(R6, R5);
            scamp5_kernel_end();
        }

        // ===== READ ENTIRE R6 AS BITMAP =====
        memset(dreg_bitmap, 0, sizeof(dreg_bitmap));
        scamp5_scan_dreg(R6, dreg_bitmap, 0, 255);

        // ===== EXTRACT ALL SET PIXELS =====
        int n_pixels = 0;
        for(int row = 0; row < 256 && n_pixels < MAX_PIXELS; row++){
            int row_offset = row * 32;
            for(int byte_idx = 0; byte_idx < 32 && n_pixels < MAX_PIXELS; byte_idx++){
                uint8_t b = dreg_bitmap[row_offset + byte_idx];
                if(b == 0) continue;
                for(int bit = 0; bit < 8 && n_pixels < MAX_PIXELS; bit++){
                    if(b & (1 << bit)){
                        pixels[n_pixels].col = byte_idx * 8 + bit;
                        pixels[n_pixels].row = row;
                        pixels[n_pixels].cluster_id = -1;
                        n_pixels++;
                    }
                }
            }
        }

        // ===== C++ CONNECTED COMPONENTS CLUSTERING =====
        // Union-Find based on adjacency (within CLUSTER_RADIUS)
        int n_clusters = 0;
        for(int i = 0; i < n_pixels; i++){
            if(pixels[i].cluster_id != -1) continue;
            
            // Start new cluster
            pixels[i].cluster_id = n_clusters;
            
            // BFS-like expansion: assign all nearby pixels to this cluster
            // Iterate multiple times until no more pixels added (handles chains)
            bool changed = true;
            while(changed){
                changed = false;
                for(int j = 0; j < n_pixels; j++){
                    if(pixels[j].cluster_id == n_clusters) continue;
                    // Check if pixel j is near any pixel already in this cluster
                    for(int k = 0; k < n_pixels; k++){
                        if(pixels[k].cluster_id != n_clusters) continue;
                        int dc = pixels[j].col - pixels[k].col;
                        int dr = pixels[j].row - pixels[k].row;
                        if(dc < 0) dc = -dc;
                        if(dr < 0) dr = -dr;
                        if(dc <= CLUSTER_RADIUS && dr <= CLUSTER_RADIUS){
                            pixels[j].cluster_id = n_clusters;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            n_clusters++;
            if(n_clusters >= MAX_MARKERS) break;
        }

        // ===== COMPUTE CENTROIDS =====
        for(int c = 0; c < n_clusters; c++){
            centroids[c].col = 0;
            centroids[c].row = 0;
            centroids[c].n_pixels = 0;
        }
        for(int i = 0; i < n_pixels; i++){
            int c = pixels[i].cluster_id;
            if(c >= 0 && c < MAX_MARKERS){
                centroids[c].col += pixels[i].col;
                centroids[c].row += pixels[i].row;
                centroids[c].n_pixels++;
            }
        }
        for(int c = 0; c < n_clusters; c++){
            if(centroids[c].n_pixels > 0){
                centroids[c].col /= centroids[c].n_pixels;
                centroids[c].row /= centroids[c].n_pixels;
            }
        }

        // ===== OUTPUT =====
        if(csv){
            for(int c = 0; c < n_clusters; c++){
                fprintf(csv, "%d,%d,%.2f,%.2f,%d\n", 
                        frame_no, c, centroids[c].col, centroids[c].row, centroids[c].n_pixels);
            }
        }

        printf("Frame %d: %d pixels -> %d markers (erode=%d, threshold=%d)\n", 
               frame_no, n_pixels, n_clusters, erode_iter, threshold);
        fflush(stdout);
        
        if(frame_no % 10 == 0 && n_clusters > 0){
            printf("  First 10 markers: ");
            for(int c = 0; c < 10 && c < n_clusters; c++){
                printf("(%.0f,%.0f) ", centroids[c].col, centroids[c].row);
            }
            printf("\n");
            fflush(stdout);
        }

        if(vs_gui_is_on()){
            scamp5_output_image(A, display_input);
            scamp5_output_image(R5, display_threshold);
            scamp5_output_image(R6, display_eroded);
            scamp5_output_image(R6, display_dots);
        }
        
        frame_no++;
        if(frame_no >= 128){
            printf("\n=== Done. CSV: /home/priyanshu/scamp5_results/marker_centroids_v18.csv\n");
            fflush(stdout);
            if(csv) fclose(csv);
            break;
        }
    }
    return 0;
}
