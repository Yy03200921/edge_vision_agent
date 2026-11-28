#include "get_error.h"
#include <stdio.h>

#define ERROR_RX_BUF_SIZE (30U)
#define ERROR_PARSE_ITEMS (2)
#define ERROR_PARSE_ITEMS_WITH_SEQ (3)

uint8_t error_dist;
<<<<<<< HEAD
// 设置缓冲区
char buffer[30];
uint8_t index_ = 0;
float error_x;
float error_y;

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart){
	if(huart->Instance == USART1){
		// 判断输入的数
		if(error_dist == '\n'){// 结束符
			buffer[index_] = '\0';
            sscanf(buffer, "%f,%f", &error_x, &error_y);
			// 重置下一个数据
            index_ = 0;
			
			// 发送校验
			char buf[50];
			// 格式化小数为字符串
            sprintf(buf, "%.2f, %.2f\r\n", error_x, error_y);
            HAL_UART_Transmit(huart, (uint8_t *)buf, strlen(buf), 50);
			
=======

// 串口数据来自外部设备，必须限制帧长度，避免半包或噪声导致越界。
static char buffer[ERROR_RX_BUF_SIZE];
static uint8_t index_ = 0;

// 下面这些状态会被UART中断写入、被主循环读取，volatile用于保证
// 主循环每次都从内存重新读取最新值，而不是使用编译器缓存的旧值。

// 控制算法实际使用的视觉误差，只在完整帧解析成功后才更新。
volatile float error_x;
volatile float error_y;

// 最近一次成功解析完整帧的时间，用来判断是否还在收到新指令。
volatile uint32_t error_last_rx_tick;

// 最近一次收到任意字节的时间，用来判断未完成的半包是否超时。
volatile uint32_t error_last_byte_tick;

// 成功解析的帧数，用于串口调试时观察是否持续收到有效数据。
volatile uint32_t error_frame_count;

// 新协议带帧号，主控可通过帧号跳变判断中间是否丢了完整帧。
volatile uint16_t error_last_seq;
volatile uint8_t error_seq_valid;
volatile uint32_t error_lost_frame_count;
volatile uint8_t error_sequence_error;

// 主循环只在该标志为1时执行电机控制，避免坏帧或断线后误动作。
volatile uint8_t error_frame_valid;

// 以下错误标志用于区分格式错误、超长帧和UART硬件错误，便于调试。
volatile uint8_t error_parse_error;
volatile uint8_t error_rx_overflow;
volatile uint8_t error_uart_error;

void Error_DiscardRxFrame(void){
    // 半包超时、溢出或UART错误后丢弃当前帧，防止和下一帧粘在一起。
	index_ = 0;
	buffer[0] = '\0';
}

static void Error_UpdateSequence(uint16_t seq){
	if(error_seq_valid != 0U){
		uint16_t expected_seq = (uint16_t)(error_last_seq + 1U);

		if(seq != expected_seq){
			// 帧号跳变说明中间有完整帧没收到；uint16_t差值可处理回绕。
			error_lost_frame_count += (uint16_t)(seq - expected_seq);
			error_sequence_error = 1;
		}
	}

	error_last_seq = seq;
	error_seq_valid = 1;
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart){
	if(huart->Instance == USART1){
		// 记录任意字节到达时间，用于主循环判断半包是否超时。
		error_last_byte_tick = HAL_GetTick();

		if(error_dist == '\n'){
			// 以换行作为帧边界，可连续处理多帧粘在一起到达的情况。
			buffer[index_] = '\0';
			float parsed_x;
			float parsed_y;
			uint16_t parsed_seq;

			if(sscanf(buffer, "%hu,%f,%f", &parsed_seq, &parsed_x, &parsed_y) ==
			   ERROR_PARSE_ITEMS_WITH_SEQ){
				Error_UpdateSequence(parsed_seq);
				// 只有完整解析出两个误差值才更新控制输入，坏帧不覆盖旧数据。
				error_x = parsed_x;
				error_y = parsed_y;
				error_last_rx_tick = HAL_GetTick();
				error_frame_count++;
				error_frame_valid = 1;
				error_parse_error = 0;
				error_uart_error = 0;
			}
			else if(sscanf(buffer, "%f,%f", &parsed_x, &parsed_y) == ERROR_PARSE_ITEMS){
				// 兼容旧格式"x,y"，但旧格式没有帧号，无法判断是否丢包。
				// 只有完整解析出两个误差值才更新控制输入，坏帧不覆盖旧数据。
				error_x = parsed_x;
				error_y = parsed_y;
				error_last_rx_tick = HAL_GetTick();
				error_frame_count++;
				error_frame_valid = 1;
				error_parse_error = 0;
				error_uart_error = 0;
			}
			else{
				// 格式错误时让主循环停机等待下一帧，避免误动作。
				error_parse_error = 1;
				error_frame_valid = 0;
			}

			Error_DiscardRxFrame();
			error_rx_overflow = 0;
>>>>>>> 6a3c08559140d48a997b15ec7ff0d4f24a9e110c
		}
		else if(error_dist != '\r'){
			if(index_ < (ERROR_RX_BUF_SIZE - 1U)){
				buffer[index_++] = error_dist;
			}
			else{
				// 超长帧通常来自噪声或协议错误，直接丢弃比截断解析安全。
				Error_DiscardRxFrame();
				error_rx_overflow = 1;
				error_frame_valid = 0;
			}
		}
			
		HAL_UART_Receive_IT(huart, &error_dist, 1);
	}
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart){
	if(huart->Instance == USART1){
		// UART硬件错误后重启接收，否则后续帧可能再也进不来。
		Error_DiscardRxFrame();
		error_uart_error = 1;
		error_frame_valid = 0;
		HAL_UART_Receive_IT(huart, &error_dist, 1);
	}
}
