#ifndef PID_H
#define PID_H

float PID_Ctrl_x(float error);
void PID_Reset_x(void);
float PID_Ctrl_y(float error);
void PID_Reset_y(void);

#endif
