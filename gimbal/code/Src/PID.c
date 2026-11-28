#include "PID.h"
#include <math.h>

/** x轴控制 **/
float Kp_x = 0.0f; // 电机反应
float Kd_x = 0.0f; // 抖动 刹车
float last_error_x = 0;
float D_error_x = 0;

float PID_Ctrl_x(float error){
    float vel;

	D_error_x = error - last_error_x;
	if(D_error_x > 10) D_error_x = 10;
	if(D_error_x < -10) D_error_x = -10;
	
    // P
	if(fabs(error) < 20) Kp_x = 0.10;
    float P = Kp_x  * error;
	
    // D
    float D = Kd_x * D_error_x;

    vel = P + D;

    last_error_x = error;
	
	// 分段调速
    float abs_err = fabs(error);
    if(abs_err < 20) vel *= 0.2f;
	else if(abs_err < 50) vel *= 0.3f;
	else if(abs_err < 100) vel *= 0.4f;
	else if(abs_err < 200) vel *= 0.1f;
	else vel *= 0.5f;

    if(vel > 30) vel = 30;
    if(vel < -30) vel = -30;

    return vel;
}

void PID_Reset_x(void){
	D_error_x = 0;
	last_error_x = 0;
}

/** y轴控制 **/
float Kp_y = 0.02f;
float Kd_y = 8.0f;
float last_error_y = 0;
float D_error_y = 0;

float PID_Ctrl_y(float error){
    float vel;

	D_error_y = error - last_error_y;
	if(D_error_y > 10) D_error_y = 10;
	if(D_error_y < -10) D_error_y = -10;
	
    // P
	if(fabs(error) < 20) Kp_y = 0.10;
    float P = Kp_y * error;
	
    // D
    float D = Kd_y * D_error_y;

    vel = P + D;

    last_error_y = error;
	
	// 分段调速
    float abs_err = fabs(error);
    if(abs_err < 20) vel *= 0.2f;
	else if(abs_err < 50) vel *= 0.3f;
	else if(abs_err < 100) vel *= 0.4f;
	else if(abs_err < 200) vel *= 0.1f;
	else vel *= 0.5f;

    if(vel > 30) vel = 30;
    if(vel < -30) vel = -30;

    return vel;
}

void PID_Reset_y(void){
	D_error_y = 0;
	last_error_y = 0;
}
