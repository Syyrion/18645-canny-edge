#include "pipeline.h"
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int edge(int x, int n) { return x < 0 ? 0 : x >= n ? n-1 : x; }

static int number(const char *s)
{
    char *end;
    long n = strtol(s,&end,10);
    return *s && !*end && n > 0 && n < INT_MAX-128 ? (int)n : 0;
}

static int run(int w, int h, int reps)
{
    if (!w || !h) return 1;
    size_t pitch = ((size_t)w+63)/64*64;
    if (pitch > SIZE_MAX/sizeof(float)/h) return 1;
    size_t bytes = pitch*h*sizeof(int16_t);
    size_t stride = (size_t)w + (reps ? 0 : 13);
    uint8_t *src = malloc(stride*h);
    int16_t *gx = aligned_alloc(64,bytes), *gy = aligned_alloc(64,bytes);
    float *blur = reps ? NULL : malloc((size_t)w*h*sizeof(float));
    int rc = 1;
    if (!src || !gx || !gy || (!reps && !blur)) goto done;
    uint32_t seed = 812;
    for (size_t i=0; i<stride*h; ++i) {
        seed = 1664525u*seed+1013904223u;
        src[i] = (uint8_t)(seed >> 24);
    }
    if (!reps)
        for (size_t i=0; i<bytes/sizeof(int16_t); ++i) gx[i]=gy[i]=INT16_MIN;
    double start = omp_get_wtime();
    for (int i=0; i<(reps ? reps : 1); ++i)
        gaussian_sobel_panels(src,stride,w,h,gx,pitch,gy,pitch);
    if (reps) {
        double elapsed = omp_get_wtime()-start;
        printf("Kernel seconds %.6f  useful GFLOP/s %.3f\n", elapsed,
               16.0*w*h*reps/(elapsed*1e9));
    }
    if (blur) {
        for (int y=0; y<h; ++y)
            for (int x=0; x<w; ++x) {
                double sum=0;
                for (int j=-1; j<=1; ++j)
                    for (int k=-1; k<=1; ++k)
                        sum += (double)src[(size_t)edge(y+j,h)*stride+edge(x+k,w)]
                               *(j==0 ? 2 : 1)*(k==0 ? 2 : 1);
                blur[(size_t)y*w+x]=(float)(sum/16);
            }
    }
    double checksum=0;
    for (int y=0; y<h; ++y)
        for (int x=0; x<w; ++x) {
            size_t i=(size_t)y*pitch+x;
            checksum += abs(gx[i])+abs(gy[i]);
            if (blur) {
                double rx=0, ry=0;
                for (int j=-1; j<=1; ++j)
                    for (int k=-1; k<=1; ++k) {
                        double p=blur[(size_t)edge(y+j,h)*w+edge(x+k,w)];
                        rx += k*(j==0 ? 2 : 1)*p;
                        ry += j*(k==0 ? 2 : 1)*p;
                    }
                if (gx[i] != nearbyint(rx) || gy[i] != nearbyint(ry)) {
                    fprintf(stderr,"Mismatch at (%d,%d) in %dx%d\n",x,y,w,h);
                    goto done;
                }
            }
        }
    printf("%dx%d checksum %.12g\n",w,h,checksum);
    if (!reps)
        for (int y=0; y<h; ++y)
            for (size_t x=w; x<pitch; ++x)
                if (gx[y*pitch+x]!=INT16_MIN || gy[y*pitch+x]!=INT16_MIN) goto done;
    rc=0;
done:
    free(blur); free(gy); free(gx); free(src);
    return rc;
}

int main(int argc,char **argv)
{
    if (argc==2 && !strcmp(argv[1],"check")) {
            if (run(16,5,0) || run(64,10,0) || run(80,15,0) ||
                run(144,25,0) || run(1024,770,0)) return 1;
        const int sizes[][2] = {{1,1},{1,41},{259,1},{15,4},{17,6},{127,19},
                                {128,21},{129,20},{130,21},{257,41},{1023,769}};
        for (size_t i=0; i<sizeof sizes/sizeof sizes[0]; ++i)
            if (run(sizes[i][0],sizes[i][1],0)) return 1;
        puts("PASS: both gradient planes match the row-major reference");
        return 0;
    }
    if (argc==5 && (!strcmp(argv[1],"bench") || !strcmp(argv[1],"panels")) && number(argv[4]))
        return run(number(argv[2]),number(argv[3]),number(argv[4]));
    fprintf(stderr,"Usage: %s check | {bench|panels} WIDTH HEIGHT REPS\n",argv[0]);
    return 1;
}

