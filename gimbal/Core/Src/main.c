/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "motor.h"
#include "get_error.h"
#include "PID.h"
#include <math.h>
#include <stdio.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
// 串口接收超时，超过这个时间没有收到新帧就认为视觉数据过期，停机等待新帧。
#define UART_ERROR_TIMEOUT_MS (200U)

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_TIM2_Init();
  MX_USART1_UART_Init();
  MX_TIM5_Init();
  /* USER CODE BEGIN 2 */
  // 串口中断使能
  HAL_UART_Receive_IT(&huart1, &error_dist, 1);
  
  // 启动pwm
  Motor_Init_x();
  Motor_Init_y();
  
  // 使能
  Motor_Enable_x(Enable);
  Motor_Enable_y(Enable);
<<<<<<< HEAD
=======

  // 上电后先认为没有有效视觉数据，超时逻辑会保持电机停止。
  error_last_rx_tick = HAL_GetTick();
  error_last_byte_tick = error_last_rx_tick;
  
>>>>>>> 6a3c08559140d48a997b15ec7ff0d4f24a9e110c
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */
    uint32_t now = HAL_GetTick();

    // 没有有效帧或数据过期时停机，避免通信中断后继续执行旧误差。
    if((error_frame_valid == 0U) ||
       ((now - error_last_rx_tick) > UART_ERROR_TIMEOUT_MS)){
      Motor_Stop_x();
      Motor_Stop_y();
      PID_Reset_x();
      PID_Reset_y();
      error_frame_valid = 0U;

      // 只有接收空闲也超时时才清半包，避免正在接收的新帧被主循环打断。
      if((now - error_last_byte_tick) > UART_ERROR_TIMEOUT_MS){
        Error_DiscardRxFrame();
      }
      continue;
    }

    // xy轴距离误差补偿
	  float x = error_x;
	  float y = error_y;
	  //Motor_Stop();
	  if(fabs(x) < 5){
		  Motor_Stop_x();
		  PID_Reset_x();
	  }
	  else{
		  float vel_x = PID_Ctrl_x(x);
	  
		  // 限幅
		  vel_x = (vel_x > 50) ? 50 : vel_x;
		  vel_x = (vel_x < -50) ? -50 : vel_x;

		  uint8_t speed_x = (uint8_t)(fabs(vel_x) + 0.5f);
		  //if(speed_f > 0 && speed_f < 1) speed_f = 1;

		  // 判断方向
		  if(vel_x > 0){
			  Motor_SetDir_x(RIGHT);
			  Motor_SetSpeed_x(speed_x);
		  }
		  else{
			  Motor_SetDir_x(LEFT);
			  Motor_SetSpeed_x(speed_x);
		  }
	  }
	  
	  if(fabs(y) < 5){
		  Motor_Stop_y();
		  PID_Reset_y();
	  }
	  else{
		  float vel_y = PID_Ctrl_y(y);
	  
		  // 限幅
      vel_y = (vel_y > 50) ? 50 : vel_y;
		  vel_y = (vel_y < -50) ? -50 : vel_y;

		  //if(speed_f > 0 && speed_f < 1) speed_f = 1;
		  uint8_t speed_y = (uint8_t)(fabs(vel_y) + 0.5f);

		  // 判断方向
		  if(vel_y > 0){
			  Motor_SetDir_y(LEFT);
			  Motor_SetSpeed_y(speed_y);
		  }
		  else{
			  Motor_SetDir_y(RIGHT);
			  Motor_SetSpeed_y(speed_y);
		  }
	  }
    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLM = 4;
  RCC_OscInitStruct.PLL.PLLN = 145;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
