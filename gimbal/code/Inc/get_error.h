#ifndef GET_ERROR_H
#define GET_ERROR_H

#include "main.h"

extern uint8_t error_dist;

// 这些变量在UART接收中断回调里更新，在main主循环里读取，
// 所以使用volatile，避免编译器把主循环中的读取优化成旧值。

// 最近一帧成功解析出的视觉误差；只有完整收到"x,y\n"并解析成功才更新。
extern volatile float error_x;
extern volatile float error_y;

// 最近一次"完整有效帧"的时间，用于判断视觉数据是否过期。
extern volatile uint32_t error_last_rx_tick;

// 最近一次"任意字节"到达的时间，用于判断半包是否已经接收超时。
extern volatile uint32_t error_last_byte_tick;

// 成功解析的帧计数，用于调试是否还在连续收到有效视觉数据。
extern volatile uint32_t error_frame_count;

// 最近一次收到的帧号；只有新协议"seq,x,y\n"才会更新它。
extern volatile uint16_t error_last_seq;

// 是否已经收到过带帧号的新协议帧；避免旧协议帧影响丢包判断。
extern volatile uint8_t error_seq_valid;

// 检测到帧号跳变时累计估算丢失的帧数，用于判断是否发生丢包。
extern volatile uint32_t error_lost_frame_count;

// 帧号不连续标志；说明串口中间可能丢了完整一帧或多帧。
extern volatile uint8_t error_sequence_error;

// 当前误差是否来自一帧完整有效数据；无效时主循环会停机等待新帧。
extern volatile uint8_t error_frame_valid;

// 帧格式错误标志，例如收到"abc\n"或只收到"12,\n"。
extern volatile uint8_t error_parse_error;

// 接收缓冲区溢出标志，通常表示一帧太长、丢了换行或串口有噪声。
extern volatile uint8_t error_rx_overflow;

// UART硬件错误标志，例如噪声、帧错误、溢出等HAL上报的异常。
extern volatile uint8_t error_uart_error;

// 丢弃正在接收但尚未完成的半包，防止它和下一帧拼接成错误数据。
void Error_DiscardRxFrame(void);
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart);
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart);

#endif
