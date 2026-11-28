#include "motor.h"

// 获取htim2 5
extern TIM_HandleTypeDef htim2;
extern TIM_HandleTypeDef htim5;

// 初始化
void Motor_Init_x(void){
  HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_1);
}

void Motor_Init_y(void){
  HAL_TIM_PWM_Start(&htim5, TIM_CHANNEL_2);
}

// 设置速度 1-100 速度阈值设为 f = 2000hz
void Motor_SetSpeed_x(uint8_t vel){
	// arr_sys = 100 - 1 fsys = 1000
	// 5000hz arr_max = 20 -1 对应 vel = 100
	// 1000hz arr_min = 100 - 1 对应 vel = 1
	// arr控频率 fsys = 72m psc = 720
	uint16_t arr;
	arr = 2.5*(((-0.8)*vel) + 99.2);
	//uint16_t ccr = vel * 1000 / 100; // ARR=1000
    __HAL_TIM_SET_AUTORELOAD(&htim2, arr);
	// ccr控50占空比
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, arr/2);
	if(vel == 0){
		__HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, 0);
	}
}

void Motor_SetSpeed_y(uint8_t vel){
	uint16_t arr;
	arr = 2.5*(((-0.8)*vel) + 99.2);
    __HAL_TIM_SET_AUTORELOAD(&htim5, arr);
    __HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_2, arr/2);
	if(vel == 0){
		__HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_2, 0);
	}
}

// 设置方向
void Motor_SetDir_x(MotorDir dir){
    if(dir) HAL_GPIO_WritePin(GPIOA, GPIO_PIN_6, GPIO_PIN_SET);
    else HAL_GPIO_WritePin(GPIOA, GPIO_PIN_6, GPIO_PIN_RESET);
}

void Motor_SetDir_y(MotorDir dir){
    if(dir) HAL_GPIO_WritePin(GPIOC, GPIO_PIN_4, GPIO_PIN_SET);
    else HAL_GPIO_WritePin(GPIOC, GPIO_PIN_4, GPIO_PIN_RESET);
}

// 使能
void Motor_Enable_x(MotorEnable en){
    if(en) HAL_GPIO_WritePin(GPIOA, GPIO_PIN_7, GPIO_PIN_RESET);
    else HAL_GPIO_WritePin(GPIOA, GPIO_PIN_7, GPIO_PIN_SET);
}

void Motor_Enable_y(MotorEnable en){
    if(en) HAL_GPIO_WritePin(GPIOC, GPIO_PIN_5, GPIO_PIN_RESET);
    else HAL_GPIO_WritePin(GPIOC, GPIO_PIN_5, GPIO_PIN_SET);
}

// 停止
void Motor_Stop_x(void){
	__HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, 0);
}

void Motor_Stop_y(void){
	__HAL_TIM_SET_COMPARE(&htim5, TIM_CHANNEL_2, 0);
}
