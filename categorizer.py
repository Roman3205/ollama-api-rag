import ollama
import os
import json

model = "llama3.2"

input_file = './data/meal.txt'
output_file = './data/meal_categorized.txt'

if not os.path.exists(input_file):
    print(f"Input file '{input_file}' does not exist.")
    exit(1)

with open(input_file, 'r') as file:
    items = file.read().splitlines()

prompt = f"""
You are a helpful assistant that categorizes meal items into the following categories: "Breakfast", "Lunch", "Dinner", "Snack".
Categorize alphabetically the following meal items:
{items}
Provide the output in the format: "item: category".
"""

try:
    response = ollama.generate(model=model, prompt=prompt, stream=False, format=json.dumps(obj={'item': str, 'weight': int}))
    categorized_items = response.get('response', '')
    print(categorized_items)

    # with open(output_file, 'w') as file:
        # file.write(categorized_items.strip())
    
    # print(f"Categorized items have been written to '{output_file}'.")

except Exception as e:
    print(f"An error occurred: {e}")