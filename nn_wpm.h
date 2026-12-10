#ifndef NN_WPM_H
#define NN_WPM_H

#define NN_WPM_WIN 16
#define NN_WPM_FEAT 3
#define NN_WPM_C1 24
#define NN_WPM_C2 32
#define NN_WPM_HID 32

int nn_wpm_weights_loaded(void);
void nn_wpm_build_input(const double *durs, const double *gaps, int count,
                        float out_x[NN_WPM_WIN][NN_WPM_FEAT]);
int nn_wpm_estimate(const double *durs, const double *gaps, int count,
                    double *out_dot_ms, double *out_dah_ms);

#endif // NN_WPM_H
