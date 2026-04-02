from ollama import Client
import os
from dotenv import load_dotenv

load_dotenv()

client = Client(headers={"Authorization": f'Bearer {os.getenv("OLLAMA_API_KEY")}'})
tools = {'web_search': client.web_search, 'web_fetch': client.web_fetch}

messages = [{'role': 'user', 'content': "What is happening in the world today?"}]

processing = True
while processing:
    response = client.chat(
        model='qwen3.5:2b',
        messages=messages,
        tools=[client.web_search, client.web_fetch],
        think=True
    )
    
    if response.message.thinking:
        print('Model is thinking: ', response.message.thinking)
    if response.message.content:
        print('Content: ', response.message.content)
    
    messages.append(response.message.model_dump())

    if response.message.tool_calls:
        for tool_call in response.message.tool_calls:
            function_to_call = tools.get(tool_call.function.name)
            if function_to_call:
                args = tool_call.function.arguments
                result = function_to_call(**args)

                messages.append({'role': 'tool', 'content': str(result)[:2000 * 4], 'tool_name': tool_call.function.name})
            else:
                messages.append({'role': 'tool', 'content': f'Tool {tool_call.function.name} not found', 'tool_name': tool_call.function.name})
    else:
        processing = False