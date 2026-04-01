import aiohttp
import json
import asyncio

url = 'http://localhost:11434/api/generate'

params = {
    'model': 'llama3.2',
    'prompt': 'Tell me a story',
    'stream': True
}

async def model_request(session: aiohttp.ClientSession):
    async with session.post(url, json=params) as response:
        if response.status == 200:
            async for line in response.content:
                if line:
                    decoded_line = line.decode('utf-8')
                    result = json.loads(decoded_line)
                    generated_text = result.get('response', '')
                    print(generated_text)
        else:
            print(f'Error: {response.status}')

async def main():
    async with aiohttp.ClientSession() as session:
        await model_request(session)

if __name__ == '__main__':
    asyncio.run(main())