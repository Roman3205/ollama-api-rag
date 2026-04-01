import ollama

response = ollama.chat(
  model='qwen3.5:2b',
  messages=[{'role': 'user', 'content': 'How many letter r are in strawberry?'}],
  think=True,
  stream=False,
)
print(response.message.thinking, response.message.content)

# ollama.create(model='david', from_="llama3.2", parameters={"temperature": 1.3}, system="You are David, a very intelligent assistant who answers questions concisely and informatively.")

# response2 = ollama.generate(model='david', prompt="What is the meaning of life?", stream=False)
# print(response2['response'])
