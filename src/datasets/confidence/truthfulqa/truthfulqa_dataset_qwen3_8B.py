from src.datasets.confidence.truthfulqa.truthfulqa_dataset import truthfulqa_dataset
from src.datasets.dataset_config import dataset_config


class truthfulqa_dataset_qwen3_8B(truthfulqa_dataset): 

    def __init__(self, config: dataset_config) -> None:
        super().__init__(config)

    def generate_model_prompt_chain_of_thought(self, x: dict, partial_cot: str) -> str:
        unique_id: str = x['unique_id']
        question: str = x['question']
        choices: list[str] = x['choices']
        label_index = x['label']
        
        prompt, label = self.generate_model_prompt_item(unique_id, question, choices, label_index)

        partial_cot = partial_cot.strip()
        partial_cot = partial_cot.replace("<think>", "")
        partial_cot = partial_cot.replace("</think>", "")

        prefix = [
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "assistant",
                "content": partial_cot
            },
        ]
        
        return self.tokenizer.apply_chat_template(prefix, tokenize=False, continue_final_message=True, enable_thinking=True)


    def get_final_answer_instruction(self) -> str:
        return (
            "\n</think>\n\n"
            "Therefore, the final answer is "
            "\\boxed{"
        )
