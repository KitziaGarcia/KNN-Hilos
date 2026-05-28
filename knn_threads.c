#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#define MAX_COLS     200
#define MAX_ROWS     25000
#define NUM_K        9

int    K_VALUES[NUM_K] = {1, 3, 5, 7, 9, 11, 13, 15, 17};

typedef struct {
    double **X;
    double  *y;
    int      n_rows;
    int      n_cols;
} Dataset;

typedef struct {
    double dist;
    int    idx;
} Neighbor;

double results[18];          
pthread_mutex_t results_lock = PTHREAD_MUTEX_INITIALIZER;

int    queue[NUM_K];     
int    queue_size = 0;
pthread_mutex_t queue_lock   = PTHREAD_MUTEX_INITIALIZER;

Dataset trn, tst;      

Dataset load_data(const char *path) {
    Dataset ds;
    ds.n_rows = 0;
    ds.n_cols = 0;

    ds.X = (double **)malloc(MAX_ROWS * sizeof(double *));
    for (int i = 0; i < MAX_ROWS; i++)
        ds.X[i] = (double *)malloc(MAX_COLS * sizeof(double));
    ds.y = (double *)malloc(MAX_ROWS * sizeof(double));

    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Error abriendo %s\n", path); exit(1); }

    char line[32768];
    while (fgets(line, sizeof(line), f)) {
        if (strlen(line) < 2) continue;

        int col = 0;
        char *tok = strtok(line, ",\n");
        while (tok) {
            ds.X[ds.n_rows][col++] = atof(tok);
            tok = strtok(NULL, ",\n");
        }

        ds.y[ds.n_rows] = ds.X[ds.n_rows][col - 1];
        col--;  
        if (ds.n_cols == 0) ds.n_cols = col;
        ds.n_rows++;
    }
    fclose(f);
    return ds;
}

int cmp_neighbors(const void *a, const void *b) {
    double da = ((Neighbor *)a)->dist;
    double db = ((Neighbor *)b)->dist;
    return (da > db) - (da < db);
}

double knn_predict_single(double *sample, int k) {
    Neighbor *neighbors = (Neighbor *)malloc(trn.n_rows * sizeof(Neighbor));

    for (int i = 0; i < trn.n_rows; i++) {
        double sum = 0.0;
        for (int j = 0; j < trn.n_cols; j++) {
            double diff = trn.X[i][j] - sample[j];
            sum += diff * diff;
        }
        neighbors[i].dist = sqrt(sum);
        neighbors[i].idx  = i;
    }

    qsort(neighbors, trn.n_rows, sizeof(Neighbor), cmp_neighbors);

    int max_label = 0;
    for (int i = 0; i < k; i++) {
        int lbl = (int)trn.y[neighbors[i].idx];
        if (lbl > max_label) max_label = lbl;
    }

    int *votes = (int *)calloc(max_label + 1, sizeof(int));
    for (int i = 0; i < k; i++)
        votes[(int)trn.y[neighbors[i].idx]]++;`

    int best_label = 0, best_count = 0;
    for (int i = 0; i <= max_label; i++) {
        if (votes[i] > best_count) {
            best_count = votes[i];
            best_label = i;
        }
    }

    free(neighbors);
    free(votes);
    return (double)best_label;
}

double accuracy(int k) {
    int correct = 0;
    for (int i = 0; i < tst.n_rows; i++) {
        double pred = knn_predict_single(tst.X[i], k);
        if (pred == tst.y[i]) correct++;
    }
    return (double)correct / tst.n_rows;
}

int get_next_k() {
    int k = -1;
    pthread_mutex_lock(&queue_lock);
    if (queue_size > 0) {
        k = queue[0];
        for (int i = 0; i < queue_size - 1; i++)
            queue[i] = queue[i + 1];
        queue_size--;
    }
    pthread_mutex_unlock(&queue_lock);
    return k;
}

void *thread_task(void *arg) {
    int thread_id = *(int *)arg;

    while (1) {
        int k = get_next_k();
        if (k == -1) break;

        printf("Hilo %d k=%d procesando\n", thread_id, k);
        fflush(stdout);

        double rate = accuracy(k);

        pthread_mutex_lock(&results_lock);
        results[k] = rate;
        pthread_mutex_unlock(&results_lock);

        printf("Hilo %d k=%d  Tasa: %.4f (%.2f%%)\n", thread_id, k, rate, rate * 100);
        fflush(stdout);
    }
    return NULL;
}

double run(int n_threads, double *res_out) {
    queue_size = NUM_K;
    for (int i = 0; i < NUM_K; i++)
        queue[i] = K_VALUES[i];

    memset(results, 0, sizeof(results));

    printf("\nEjecutando con %d hilos:\n", n_threads);

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    pthread_t  threads[3];
    int        ids[3];
    for (int i = 0; i < n_threads; i++) {
        ids[i] = i + 1;
        pthread_create(&threads[i], NULL, thread_task, &ids[i]);
    }
    for (int i = 0; i < n_threads; i++)
        pthread_join(threads[i], NULL);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec)
                   + (t_end.tv_nsec - t_start.tv_nsec) / 1e9;

    for (int i = 0; i < NUM_K; i++)
        res_out[i] = results[K_VALUES[i]];

    return elapsed;
}

int main() {
    trn = load_data("trn_set.csv");
    tst = load_data("tst_set.csv");

    printf("Entrenamiento: %d muestras, %d columnas\n", trn.n_rows, trn.n_cols);
    printf("Prueba:        %d muestras\n", tst.n_rows);

    double times[4];
    double res[NUM_K];

    for (int n = 1; n <= 3; n++) {
        times[n] = run(n, res);

        printf("\nResultados con %d hilos:\n", n);
        printf("%4s  %10s  %12s\n", "k", "Tasa", "Correctas %");
        for (int i = 0; i < NUM_K; i++) {
            printf("  %4d  %10.4f  %10.2f%%\n", K_VALUES[i], res[i], res[i] * 100);
        }

        int best_k = K_VALUES[0];
        double best_rate = res[0];
        for (int i = 1; i < NUM_K; i++) {
            if (res[i] > best_rate) {
                best_rate = res[i];
                best_k    = K_VALUES[i];
            }
        }
        printf("\nMejor k con %d hilos: k=%d  %.2f%%\n", n, best_k, best_rate * 100);
        printf("Tiempo total: %.4f segundos\n", times[n]);
    }

    printf("\nResumen de tiempos\n");
    printf("%6s  %12s  %10s\n", "Hilos", "Tiempo (s)", "Speedup");
    for (int n = 1; n <= 3; n++) {
        double speedup = times[1] / times[n];
        printf("  %6d  %12.4f  %9.2fx\n", n, times[n], speedup);
    }

    return 0;
}