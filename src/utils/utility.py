from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from vllm.outputs import CompletionOutput
import matplotlib.pyplot as plt
import torch
import pandas as pd
import torch.nn.functional as F
import glob
import numpy as np
import math
import re

class my_utils(object):
    
    @staticmethod
    def has_add_bos_token(tokenizer):
        if tokenizer is None: 
            return False
        
        if hasattr(tokenizer, 'init_kwargs'):
            return tokenizer.init_kwargs.get('add_bos_token', 'Not found')
        
        return False

    @staticmethod
    def calculate_entropy(logits):
        entropies = []
        for step_logits in logits:
                probs = F.softmax(step_logits, dim=-1)
                entropy = -(probs * torch.log(probs + 1e-12)).sum()
                entropies.append(entropy.item())

        return sum(entropies) / len(entropies)

    @staticmethod
    def calculate_perplexity(loss : float) -> float:
        if loss is None: 
            return None
        return math.exp(loss)

    @staticmethod
    def tensor_tostring(value):
        if value is None: 
            return None
        return value.item()

    @staticmethod
    def embedding_tostring(value):
        if value is None: 
            return None
        
        return value.shape

    @staticmethod
    def convert_model_into_hugginfacces(base_model_path, peft_model_path):
        base = AutoModelForCausalLM.from_pretrained(base_model_path)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)

        model = PeftModel.from_pretrained(base, peft_model_path)
        model = model.merge_and_unload()

        # save final model
        peft_model_path_hf = peft_model_path + '-HF'
        model.save_pretrained(peft_model_path_hf)
        tokenizer.save_pretrained(peft_model_path_hf)

    @staticmethod
    def convert_parquet_to_csv(file_full_path):
        df = pd.read_parquet(file_full_path)
        csv_file_full_path = file_full_path.replace('parquet', 'csv')
        df.to_csv(csv_file_full_path, index=False)
        print(f"Conversion completed successfully! : {csv_file_full_path}")        

    @staticmethod
    def split_csv_file(file_full_path: str, num_parts: int) -> None: 
        df = pd.read_csv(file_full_path)
        indices = np.array_split(df.index, num_parts)
        for i, idx in enumerate(indices, start=1):
            chunk = df.loc[idx]
            output_file = file_full_path.replace(".csv", f"_part_{i}.csv")
            chunk.to_csv(output_file, index=False)

    @staticmethod
    def merge_csv_files(file_name_full_path: str) -> None: 
        files = sorted(glob.glob(f"{file_name_full_path}_part_*.csv"))

        if not files:
            print("files not found")
            exit()

        df_list = [pd.read_csv(file) for file in files]
        merged_df = pd.concat(df_list, ignore_index=True)
        merged_df.to_csv(f'{file_name_full_path}.csv', index=False)

    @staticmethod
    def calculate_accuracy_training_log(file_full_path: str) -> None: 
        df = pd.read_csv(file_full_path)
        df = df[df["Split"] == "eval"]        
        result = (
            df.groupby("Trainer_Global_Step")["Accuracy"]
            .agg(
                correct="sum",  
                total="count"  
            )
        )

        result["accuracy_percent"] = 100 * (result["correct"] / result["total"])
        print(result)

    @staticmethod
    def get_loss_from_vllm_output(response, token_start: int = 0) -> float | None:
        if response.logprobs is None:
            return None

        logprobs = []
        for i in range(token_start, len(response.token_ids)):
            token_logprobs = response.logprobs[i]
            if token_logprobs is None:
                continue

            token_id = response.token_ids[i]
            if token_id not in token_logprobs:
                continue

            logprob = token_logprobs[token_id].logprob
            logprobs.append(logprob)

        if not logprobs:
            return None

        return -sum(logprobs)


    @staticmethod
    def get_avg_prob_from_vllm_output(response: CompletionOutput, token_start: int, token_end: int) -> float:
        if response.logprobs is None:
            return 0.0

        token_ids = response.token_ids[token_start:token_end]
        token_logprobs = response.logprobs[token_start:token_end]

        probs = []
        for token_id, logprobs in zip(token_ids, token_logprobs):
            if logprobs is None or token_id not in logprobs:
                continue
            probs.append(math.exp(logprobs[token_id].logprob))

        return sum(probs) / len(probs) if probs else 0.0

    @staticmethod
    def get_written_final_answer(completion: str, final_answer) -> str:
        """The answer as the model writes it: 18 and not 18.0 (GSM8K), \\dfrac and not the normalized \\frac (MATH500)."""
        boxes = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', completion)
        if isinstance(final_answer, str) and len(final_answer) > 1 and boxes:
            return boxes[-1].strip()
        return str(final_answer).removesuffix('.0')

    @staticmethod
    def get_final_answer_end_index(tokenizer, token_ids: list[int]) -> int | None:
        """Where the answer ends in a completion of a prompt that ends with "\\boxed{".

        The answer ends at the token that closes that brace; braces inside it, as in \\frac{1}{2},
        are counted.  None if the brace is never closed, so the answer was not finished.
        """
        open_braces = 1
        for i, token_id in enumerate(token_ids):
            text = tokenizer.decode([token_id])
            for character in text:
                open_braces += (character == '{') - (character == '}')
                if open_braces == 0:
                    # A token like ")}" still holds a part of the answer, "}." does not.
                    return i if text.startswith('}') else i + 1
        return None

    @staticmethod
    def refine_modelname(modelname: str) -> str:
        if modelname is None: 
            return None
        
        if modelname == 'meta-llama/Llama-3.1-8B-Instruct':
            return '/home/hr_akbari/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659'

        return modelname

