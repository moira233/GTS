// GTS index construction and similarity search with GTS
// Created on 24-01-05
#include <chrono>
#include <time.h> // METRIC: Added for clock() to measure CPU time
#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>
#include <cmath> // FOr pow()
#include "tree.cuh"
#include "file.cuh"
#include "search.cuh"
#include "update.cuh"
#include "search_v2_profiled.cuh"
#include "config.cuh"

// --- METRIC: Helper function to print GPU VRAM usage ---
void printGpuMemoryUsage(const char* stage) {
    size_t free_byte, total_byte;
    cudaError_t cuda_status = cudaMemGetInfo(&free_byte, &total_byte);
    if (cuda_status != cudaSuccess) {
        printf("Error getting GPU memory info: %s\n", cudaGetErrorString(cuda_status));
        return;
    }
    long long used_byte = (long long)total_byte - (long long)free_byte;
    printf("\n--- VRAM Usage at Stage: %s ---\n", stage);
    printf("Total VRAM: %lld bytes (%.2f MB)\n", (long long)total_byte, (double)total_byte / (1024 * 1024));
    printf("Used  VRAM: %lld bytes (%.2f MB)\n", used_byte, (double)used_byte / (1024 * 1024));
    printf("Free  VRAM: %lld bytes (%.2f MB)\n", (long long)free_byte, (double)free_byte / (1024 * 1024));
    printf("--------------------------------------\n");
}
// --- End Metric ---

int *data_info= NULL;
short *data_d= NULL;
char *data_s= NULL;
int *size_s= NULL;
int *qid_list= NULL;
int qnum;
int *max_node_num= NULL;
int *id_list= NULL;
TN *node_list= NULL;
char *file= NULL;
char *file_q= NULL;
char *file_u= NULL;
float time_index = 0;
float time_search = 0;
float time_update_s = 0;
float time_update_u = 0;
float time_data_load = 0; // METRIC: Added for data loading
int count_update_s = 0;
int count_update_u = 0;
int tree_h;
int k;   // k for knn
float r; // r for range query
int *empty_list= NULL;
int *qresult_count= NULL;
int *qresult_count_prefix= NULL;
int *result_id= NULL;
float *result_dis= NULL;
int process_type;
int search_type;

int main(int argc, char **argv)
{
    // --- METRIC: Start total CPU time measurement ---
    clock_t start_cpu_time = clock();
    // --- End Metric ---

    // --- METRIC: Print initial VRAM usage (for CUDA context) ---
    // 第一次调用CUDA API（如此处）会初始化CUDA上下文，这会占用一些显存
    printGpuMemoryUsage("Program Start (CUDA Context Initialized)");
    // --- End Metric ---

    file = argv[1];

    // METRIC: Measure data loading time
    auto s_load = std::chrono::high_resolution_clock::now();
    int method = (int)atoi(argv[6]);
    if (method == 0)
        load_fvecs(file, data_info, data_d, data_s, size_s);
    else
        load(file, data_info, data_d, data_s, size_s);
    auto e_load = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> diff_load = e_load - s_load;
    time_data_load += diff_load.count();

    process_type = (int)atoi(argv[3]);
    if (process_type != 2)
    {
        file_q = argv[2];
        // METRIC: Measure query loading time
        s_load = std::chrono::high_resolution_clock::now();
        loadQuery(file_q, qid_list, qnum);
        e_load = std::chrono::high_resolution_clock::now();
        diff_load = e_load - s_load;
        time_data_load += diff_load.count();

        k = (int)atoi(argv[4]);
        r = (float)stod(argv[4]);
        // TREE_ORDER = (int)atoi(argv[5]);
        // MAX_SIZE = (int)atoi(argv[6]);
        // MAX_H = (int)atoi(argv[7]);
        // DIS_CODE = (int)atoi(argv[8]);
        // INFI_DIS = (int)atoi(argv[9]);
        // float temp_s = (float)stod(argv[10]);
        // input_size = temp_s * 1024 * 1024 * 1024;
        // printf("%f, %f\n", temp_s, input_size);
    }
    else
    {
        file_u = argv[2];
        // METRIC: Measure update loading time
        s_load = std::chrono::high_resolution_clock::now();
        loadUpdate(file_u, update_list, update_num);
        e_load = std::chrono::high_resolution_clock::now();
        diff_load = e_load - s_load;
        time_data_load += diff_load.count();

        // search_type = (int)atoi(argv[4]);
        search_type = 1;
        // k = (int)atoi(argv[5]);
        r = (float)stod(argv[4]);
        // TREE_ORDER = (int)atoi(argv[6]);
        // MAX_SIZE = (int)atoi(argv[7]);
        // MAX_H = (int)atoi(argv[8]);
        // DIS_CODE = (int)atoi(argv[9]);
        // INFI_DIS = (int)atoi(argv[10]);
        // MAX_IN_SIZE = (int)atoi(argv[11]);
    }

    // // --- METRIC: Print VRAM usage after all data loading ---
    // printGpuMemoryUsage("After Data/Query Loading");
    // // --- End Metric ---

    // Index Construction
    printf("Starting index construction...\n");
    auto s = std::chrono::high_resolution_clock::now();
    indexConstru(data_d, data_s, size_s, data_info, id_list, node_list, max_node_num, tree_h, empty_list);
    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> diff = e - s;
    time_index += diff.count();
    printf("Index construction finished.\n");

    // --- METRIC: Print VRAM usage after index construction ---
    printGpuMemoryUsage("After Index Construction");
    // --- End Metric ---

    // --- METRIC: Calculate and print index size (ESTIMATION) ---
    long long total_nodes = 0;
    // Assuming TREE_ORDER is available (it's in config.cuh, which is included)
    for (int l = 0; l <= tree_h; l++)
    {
        total_nodes += (long long)pow(TREE_ORDER, l);
    }
    // data_info[1] is dataset size (N)
    long long data_size_n = (long long)data_info[1]; 
    long long node_list_size = total_nodes * sizeof(TN);
    long long id_list_size = data_size_n * sizeof(int); 
    long long empty_list_size = total_nodes * sizeof(int); 

    printf("\n--- Index Space Metrics (ESTIMATED) ---\n");
    printf("Index Tree Height: %d\n", tree_h);
    printf("Index Tree Nodes (Estimated based on height): %lld\n", total_nodes);
    printf("Dataset Size (N): %lld\n", data_size_n);
    printf("Index Space (node_list): %lld bytes (%.2f MB)\n", node_list_size, (double)node_list_size / (1024 * 1024));
    printf("Index Space (id_list):   %lld bytes (%.2f MB)\n", id_list_size, (double)id_list_size / (1024 * 1024));
    printf("Index Space (empty_list): %lld bytes (%.2f MB)\n", empty_list_size, (double)empty_list_size / (1024 * 1024));
    printf("Total Index Space (Estimated): %lld bytes (%.2f MB)\n", node_list_size + id_list_size + empty_list_size, (double)(node_list_size + id_list_size + empty_list_size) / (1024 * 1024));
    printf("--------------------------------------\n");
    // --- End Metric ---

    // knn
    if (process_type == 0)
    {
        FILE *fcost = fopen(argv[5], "w");
        fprintf(fcost, "Knn search num: %d\nResult radius: \n", k);
        fflush(fcost);

        // knn
        s = std::chrono::high_resolution_clock::now();
        searchIndexKnnV2(data_d, node_list, id_list, max_node_num, qid_list, qnum, k, tree_h, data_info, empty_list, data_s, size_s);
        e = std::chrono::high_resolution_clock::now();
        diff = e - s;
        time_search += diff.count();

        // Output results
        for (int i = 0; i < qnum; i++)
        {
            fprintf(fcost, "%f ", res_dis[i]);
            fflush(fcost);
        }
        
        // METRIC: Print all times
        printf("\n--- Performance Summary (kNN) ---\n");
        printf("Time of data loading (HtoD): %f s (Wall Time)\n", time_data_load);
        printf("Time of index construction: %f s (Wall Time)\n", time_index);
        printf("Search time (Total): %f s (Wall Time)\n", time_search);
        printf("Search time (Avg per query): %f s (Wall Time)\n", time_search / qnum);
        printf("---------------------------------\n");
        
        fprintf(fcost, "\nTime of index construction: %f\n", time_index);
        fprintf(fcost, "Search time: %f\n", time_search / qnum);
        fflush(fcost);
        fclose(fcost);
    }

    // Range query
    else if (process_type == 1)
    {
        FILE *fcost = fopen(argv[5], "w");
        fprintf(fcost, "Range search radius: %f\nResult num: \n", r);
        fflush(fcost);

        // Range query
        s = std::chrono::high_resolution_clock::now();
        searchIndexRnnV2(data_d, node_list, id_list, max_node_num, qid_list, qnum, r, tree_h, data_info, empty_list, data_s, size_s);
        e = std::chrono::high_resolution_clock::now();
        diff = e - s;
        time_search += diff.count();

        // Output results
        for (int i = 0; i < qnum; i++)
        {
            fprintf(fcost, "%d ", res[i]);
            fflush(fcost);
        }

        // METRIC: Print all times
        printf("\n--- Performance Summary (Range) ---\n");
        printf("Time of data loading (HtoD): %f s (Wall Time)\n", time_data_load);
        printf("Time of index construction: %f s (Wall Time)\n", time_index);
        printf("Search time (Total): %f s (Wall Time)\n", time_search);
        printf("Search time (Avg per query): %f s (Wall Time)\n", time_search / qnum);
        printf("-----------------------------------\n");

        fprintf(fcost, "\nTime of index construction: %f\n", time_index);
        fprintf(fcost, "Search time: %f\n", time_search / qnum);
        fflush(fcost);
        fclose(fcost);
    }

    // Update
    else
    {
        FILE *fcost = fopen(argv[5], "w");
        fprintf(fcost, "Range search radius (check for updates): %f\nResult num: \n", r);
        fflush(fcost);

        // Update
        updateIndexRnn(data_d, node_list, id_list, max_node_num, qid_list, 1, r, tree_h, data_info, empty_list,
                       qresult_count, qresult_count_prefix, result_id, result_dis, data_s, size_s, fcost, time_update_s, time_update_u,
                       count_update_s, count_update_u);

        // Output results
        // METRIC: Print all times
        printf("\n--- Performance Summary (Update) ---\n");
        printf("Time of data loading (HtoD): %f s (Wall Time)\n", time_data_load);
        printf("Time of index construction: %f s (Wall Time)\n", time_index);
        printf("Total update time (Avg): %f s (Wall Time)\n", time_update_s / count_update_s + time_update_u / count_update_u);
        printf("Search time in update (Avg): %f s (Wall Time)\n", time_update_s / count_update_s);
        printf("Update time in update (Avg): %f s (Wall Time)\n", time_update_u / count_update_u);
        printf("------------------------------------\n");
        
        fprintf(fcost, "\nTime of index construction: %f\n", time_index);
        fprintf(fcost, "Total update time: %f\n", time_update_s / count_update_s + time_update_u / count_update_u);
        fprintf(fcost, "Search time in update : % f\n", time_update_s / count_update_s);
        fprintf(fcost, "Update time in update: %f\n", time_update_u / count_update_u);
        fflush(fcost);
        fclose(fcost);
    }

    // --- METRIC: Print VRAM usage before releasing memory ---
    printGpuMemoryUsage("Before Releasing Memory");
    // --- End Metric ---

    // Release memory
    cudaFree(data_info);
    cudaFree(data_d);
    cudaFree(data_s);
    cudaFree(size_s);
    cudaFree(id_list);
    cudaFree(node_list);
    cudaFree(max_node_num);
    cudaFree(qid_list);
    cudaFree(empty_list);
    cudaFree(update_list);
    cudaFree(res);
    cudaFree(res_dis);

    // --- METRIC: Print VRAM usage after releasing memory ---
    printGpuMemoryUsage("After Releasing Memory");
    // --- End Metric ---


    // --- METRIC: Stop total CPU time measurement ---
    clock_t end_cpu_time = clock();
    double total_cpu_time_sec = (double)(end_cpu_time - start_cpu_time) / CLOCKS_PER_SEC;
    printf("\n--- Total Process CPU Time ---\n");
    printf("Total CPU time consumed (clock()): %f seconds\n", total_cpu_time_sec);
    printf("(This measures CPU work, not wall time or GPU time)\n");
    printf("--------------------------------\n");
    // --- End Metric ---

    return 0;
}