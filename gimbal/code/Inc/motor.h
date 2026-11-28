#ifndef MOTOR_H
#define MOTOR_H

#include "main.h"

// 方向
typedef enum{
	RIGHT = 1,
    LEFT = 0
} MotorDir;

// 使能
typedef enum{
    Enable = 1,
	DISENABLE = 0
} MotorEnable;

// 初始化
void Motor_Init_x(void);
void Motor_Init_y(void);

// 设置速度
void Motor_SetSpeed_x(uint8_t vel);
void Motor_SetSpeed_y(uint8_t vel);

// 设置方向
void Motor_SetDir_x(MotorDir);
void Motor_SetDir_y(MotorDir);

// 使能电机
void Motor_Enable_x(MotorEnable);
void Motor_Enable_y(MotorEnable);

// 停止
void Motor_Stop_x(void);
void Motor_Stop_y(void);

#endif
