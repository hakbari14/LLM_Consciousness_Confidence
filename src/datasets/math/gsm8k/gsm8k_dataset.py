from src.datasets.math.math_dataset_handler import math_dataset_handler
from src.utils.enums_class import llm_pipeline_type_enum
from src.datasets.dataset_config import dataset_config
from datasets import Dataset
from datasets import load_dataset
import re


class gsm8k_dataset(math_dataset_handler): 

    def __init__(self, config: dataset_config) -> None:
        super().__init__(config)
        self.dataset_id = "openai/gsm8k"
        self.dataset: Dataset = load_dataset(self.dataset_id, "main")
        self.train_dataset: Dataset = self.dataset["train"]
        self.test_dataset: Dataset = self.dataset["test"]
        
        if config.get_ratio_test_dataset_size() is not None: 
            self.test_dataset = self.test_dataset.train_test_split(test_size=config.get_ratio_test_dataset_size(), seed=42, shuffle=True)['test']
        
        self.instruction = self.prompt_config.get('Math', 'gsm8k')        
        self.force_generate_answer_text = '####'

    def final_answer_extraction(self, prompt: str, solution: str, target: str) -> str :
        return self.gsm8k_answer_extraction(solution)

    def generate_model_prompt(self, x):
        question = x['question']
        solution = x['answer']

        question = question + " " + self.instruction
        final_answer = self.final_answer_extraction('', solution, '')
        r1_prefix = [
            {"role": "user",
                "content":question
                },
        ]
        
        return {
                "prompt": self.tokenizer.apply_chat_template(r1_prefix, tokenize=False, add_generation_prompt=True), 
                "target": final_answer,
                "problem_id": None
                }

    def generate_model_prompt_chain_of_thought(self, x: dict, partial_cot: str) -> str:
        question = x['question'] + " " + self.instruction

        partial_cot = partial_cot.strip()
        partial_cot = partial_cot.replace("<think>", "")
        partial_cot = partial_cot.replace("</think>", "")

        prefix = [
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": partial_cot
            },
        ]
        
        if self.get_enable_thinking():
            return self.tokenizer.apply_chat_template(prefix, tokenize=False, continue_final_message=True, enable_thinking=True)
        else: 
            return self.tokenizer.apply_chat_template(prefix, tokenize=False, continue_final_message=True)


    def gsm8k_answer_extraction(self, solution: str) -> str :
        _SOLUTION_CLIP_CHARS = 300
        if len(solution) > _SOLUTION_CLIP_CHARS:
            solution = solution[-_SOLUTION_CLIP_CHARS:]

        patterns = [
            r'####.*?([0-9][0-9,]*(?:\.[0-9]+)?)',            
            r'([0-9][0-9,]*(?:\.[0-9]+)?)[^0-9]*####\s*$',            
            r'(?i)\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}',            
            r'(?i)\*\*[^*]*?(\d[\d,]*(?:\.\d+)?)[^*]*?\*\*',            
        ]

        for pattern in patterns:
            matches = list(re.finditer(pattern, solution, re.DOTALL | re.IGNORECASE))
            if not matches: continue

            last_match = matches[-1]
            x = last_match.group(1)
            try:
                return float(x.strip())
            except ValueError:
                return gsm8k_dataset.extract_number(x)

        return None

    @staticmethod
    def extract_number(text: str) -> float:
        chars_to_remove = "\\!@#$%^&*(),/"
        table = str.maketrans('', '', chars_to_remove)

        result = text.translate(table)        
        pattern = r'-?\d+\.\d+|-?\d+'
        match = re.search(pattern, result)

        if match:
            return float(match.group())
        return None
    
    def get_final_answer_instruction(self) -> str:
        return (
            "\n</think>\n\n"
            "Therefore, the final answer is "
            "\\boxed{"
        )
