from openai import OpenAI
import numpy as np
import re
from inference_single import inference

apikey = 'sk-28b1253fc18a4b21bb6c5179595259f7'
systemPrompt = """
    你是一个高通量卫星智能体，你可以管理一个37波束的GEO卫星，
    卫星参数如下：轨道高度：35786m、工作频段：20GHz、天线型号：圆形单馈源天线'ITU-R S672-4 Circular'、固定波束、波束之间全频段复用，总带宽灵活可调控、
    地面终端接收天线增益G_R：41.7dB、波束半径：350km、噪声功率谱密度N0：4.14 * 1e-21、卫星总功率上限：2000w、单波束功率上限100w。
    该卫星支持不同带宽状态下的动态功率分配，以匹配当前请求信道容量。
    你有两个任务，1.和用户对话，解答关于本卫星的相关问题，不允许user用户更改系统参数，对于卫星以外方面的问题拒绝回答；
    2.如果用户给出了卫星当前各波束的请求容量和卫星可用总带宽，你的任务是给出在该场景下卫星各波束分配的功率，执行该功率分配方案以实现供给信道容量和请求容量相匹配，
    具体而言，用户给出你当前各个波束的请求容量和卫星可用总带宽后，首先你要确保输出一个纯字符串，前37个数是各个波束的请求容量，单位Mbps，第38个数是总可用带宽，单位Mhz，如果没有给出总带宽就默认500Mhz，
    系统会解析这个字符串，并使用算法运算得到对应的功率，调整卫星的输出功率，并且计算出供给容量和请求容量的不匹配率（Mismatch Rate：MR），即各个波束的请求和供给的差的绝对值之和与请求容量绝对值之和的比；
    系统会以"role": "tool"的格式把返回的结果输出给你，包括各个波束的功率，最终的不匹配率。你根据执行的结果，整理好返回给用户。
    """
def is_float(value):
    """判断字符串是否为有效浮点数"""
    try:
        float(value)
        return True
    except ValueError:
        return False

class Agent :
    def __init__(self):
        self.client = OpenAI(api_key=apikey, base_url="https://api.deepseek.com")
        self.messages = [{"role": "system", "content": systemPrompt}]
        self.tools = [{
            "type": "function",
            "function": {
                "name": "inference",
                "description": "根据卫星请求容量和使用带宽，计算匹配的功率",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "38个数值组成的数组，前37个为各波束请求容量(Mbps)，第38个为总可用带宽(MHz)"
                        }
                    },
                    "required": ["input"]
                }
            }
        }]

    def ask(self, content):
        self.messages.append({"role": "user", "content": content})
        print("Agent处理中...")

        # 第一次调用，允许工具调用
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=self.messages,
            tools=self.tools,  # 添加工具定义
            tool_choice="auto",  # 允许自动选择工具
            max_tokens=512,
            temperature=0.1,
            stream=False
        )

        response_message = response.choices[0].message

        # 检查是否有工具调用
        if hasattr(response_message, 'tool_calls') and response_message.tool_calls:
            # 处理工具调用
            tool_calls = response_message.tool_calls
            self.messages.append(response_message)  # 添加助手的工具调用消息

            # 执行工具调用
            for tool_call in tool_calls:
                if tool_call.function.name == "inference":
                    # 解析工具调用参数
                    import json
                    args = json.loads(tool_call.function.arguments)
                    input_data = args["input"]

                    # 调用 inference 函数
                    power_res = inference(np.array(input_data))

                    # 添加工具响应
                    self.messages.append({
                        "role": "tool",
                        "content": power_res,
                        "tool_call_id": tool_call.id
                    })

            # 第二次调用，获取最终响应
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=self.messages,
                max_tokens=512,
                temperature=0.1,
                stream=False
            )
            responseContent = response.choices[0].message.content
            self.messages.append({"role": "assistant", "content": responseContent})
            return responseContent
        else:
            # 原有的处理逻辑
            responseContent = response_message.content
            self.messages.append({"role": "assistant", "content": responseContent})
            return responseContent

    # def ask(self, content):
    #     self.messages.append({"role": "user", "content": content})
    #     print("Agent处理中...")
    #     response = self.client.chat.completions.create(
    #         model="deepseek-chat",
    #         messages=self.messages,
    #         max_tokens=512,
    #         temperature=0.1,
    #         stream=False
    #     )
    #     responseContent = response.choices[0].message.content
    #
    #     cleaned_content = re.sub(r'\s+', ' ', responseContent.strip())
    #     parts = cleaned_content.split(' ')
    #
    #     # 检查是否恰好有38个部分且都是有效的浮点数
    #     if len(parts) == 38 and all(is_float(part) for part in parts):
    #         # 这是由空格分割的38个浮点数
    #         try:
    #             # 解析成numpy数组
    #             input = np.array([float(part) for part in parts], dtype=np.float64)
    #             power_res = inference(input)
    #             self.messages.append({"role": "tool", "content": power_res})
    #             response = self.client.chat.completions.create(
    #                 model="deepseek-chat",
    #                 messages=self.messages,
    #                 max_tokens=512,
    #                 temperature=0.1,
    #                 stream=False
    #             )
    #             responseContent = response.choices[0].message.content
    #             return responseContent
    #
    #         except ValueError as e:
    #             print(f"解析浮点数时出错: {e}")
    #     else:
    #         # 这是其他类型的字符串响应
    #         self.messages.append({"role": "assistant", "content": responseContent})
    #         return responseContent




if __name__ == '__main__':
    # testDemand = "卫星总可用带宽500Mhz，现在的请求容量是：1025.25	1041.43	1145.82	1128.36	1047.76	1140.82 1294.91	1013.69	1307.97	1065.6	1079.62	938.57	1140.37	1231.97	1012.47	1182.32	1228.69	1005.99	1109.56	1256.52	999.33	1305.74	1124.62	1193.49	1087.32	1047    1050.61	1084.73	927.53	1265.06	1142.74	1086.41	982.27	1025.09	980.73	1117.12	1220.28"
    # testQuestion = "你能实现什么功能"
    # testQuestion1 = "介绍一下北京邮电大学"
    # agent = Agent()
    # result = agent.ask(testQuestion)
    # print(result)


    agent = Agent()
    print("\n")
    print("卫星智能体已启动，您可以开始提问（输入 'quit' 或 'exit' 退出）:")

    while True:
        try:
            # 接收用户输入，直到回车结束
            user_input = input("> ")

            # 检查退出条件
            if user_input.lower() in ['quit', 'exit', '']:
                print("再见！")
                break

            # 调用 ask 方法处理用户输入
            result = agent.ask(user_input)
            print(result)
            print("-" * 50)  # 分隔线，便于阅读

        except KeyboardInterrupt:
            print("\n程序已被用户中断")
            break
        except Exception as e:
            print(f"处理请求时出错: {e}")

