from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_entity import direct_probability_ddm_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_evidence_log_entity import direct_probability_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity
from src.diffusion_decision_model.direct_probability.direct_probability_feature_extractor import direct_probability_feature_extractor
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_logger import direct_probability_ddm_logger
from src.datasets.dataset_handler import dataset_handler
from src.utils.utility import my_utils
from abc import ABC, abstractmethod
from transformers import AutoTokenizer
from tqdm import tqdm
from vllm import LLM, SamplingParams
from collections import defaultdict
from collections import Counter
import math
import torch
import numpy as np 
import numpy as np
import traceback
import logging
import pandas as pd
import torch.nn.functional as F
import gc
import json 
from math import ceil
from src.utils.utility import my_utils

logging.basicConfig(
    filename="error.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)        


class direct_probability_diffusion_decision_model(ABC): 

    # A prompt is chat template text and already carries the model's start and turn tokens.
    # They are to be read as those tokens (tokenizer_mode 'hf'; vLLM's own Mistral tokenizer
    # reads "[INST]" as plain characters) and no second start token is to be put in front.
    TOKENIZATION = {'add_special_tokens': False}

    def __init__(self, modelname: str, number_of_evidence: int, batch_size: int = 16, normalization_temperature: int = 1.0) -> None:
        self.modelname = modelname
        self.number_of_evidence = number_of_evidence
        self.batch_size = batch_size
        self.normalization_temperature = normalization_temperature

        if self.modelname is None:
            raise Exception('modelname is required')
        if self.number_of_evidence is None:
            raise Exception('number of evidence is required')
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = None
        self.final_answer_instruction = self.get_dataset().get_final_answer_instruction()
        

    def run(self, run_number: int) -> None:
        print(f"{'*' * 100}  {self.modelname}  {'*' * 100}")
        print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
        
        number_of_samples: int = 10
        log_list: list[direct_probability_ddm_log_entity] = self.generate_response(number_of_samples = number_of_samples)
        log_list = self.generate_self_consistency(log_list)
        
        logger = self.create_logger(run_number)
        logger.add_to_buffer_list(log_list)
        logger.write_to_log_file()
        
        print(f"{'*' * 210}")
        

    def baseline_features_extractor(self, run_number: int) -> None:
        print(f"{'*' * 100}  {self.modelname}  {'*' * 100}")
        print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
        self.load_model()
        logger = self.create_logger(run_number)
        
        df = pd.read_csv(logger.get_samples_log_file_name())
        df = self.calculate_baseline_features(df)
        df.to_csv(logger.get_samples_log_file_name(), index=False)            
        
        df = pd.read_csv(logger.get_log_file_name())
        df = self.calculate_prompt_embedding(df)
        df.to_csv(logger.get_log_file_name(), index=False)            
        
        print(f"{'*' * 210}")
        self.released_gpu_memory()

    @torch.inference_mode()
    def generate_response(self, number_of_samples: int, batch_size: int = 128) -> list[direct_probability_ddm_log_entity]: 
        self.load_vllm_model()        
        print(f"{'*' * 100}  Generate Response {'*' * 100}")
        _, test_dataset = self.get_dataset().preprocess_dataset()

        sampling_params = SamplingParams(
                max_tokens=self.get_max_new_tokens(), 
                temperature=1.0, 
                n = number_of_samples, 
                top_p= 0.9, 
                top_k=50,
                logprobs=1
            )
        
        log_list: list[direct_probability_ddm_log_entity] = []
        idx: int = 0
        batch_size = ceil(batch_size / number_of_samples)
        for i in tqdm(range(0, len(test_dataset), batch_size), desc="Processing Batches", unit="step"):
            batch_dict = test_dataset[i : i + batch_size]

            batch = [
                {key: values[j] for key, values in batch_dict.items()}
                for j in range(len(batch_dict[next(iter(batch_dict))]))
            ]

            sample_ID_list = batch_dict['sample_id']
            problem_id_list = batch_dict['problem_id']
            split_list = batch_dict['split']
            question_list = batch_dict['question']
            prompt_list = batch_dict['prompt']
            target_list = batch_dict['target']
            try:
                outputs = self.model.generate(prompt_list, sampling_params, tokenization_kwargs=self.TOKENIZATION, use_tqdm = False)
                for j, output in enumerate(outputs):
                    prompt = prompt_list[j]
                    sample_ID = sample_ID_list[j]
                    split = split_list[j]
                    target = target_list[j]
                    problem_id = problem_id_list[j]
                    question = question_list[j]
                    x = batch[j]
                    
                    log = direct_probability_ddm_log_entity()
                    log.ID = idx
                    log.x = x
                    log.sample_ID = sample_ID
                    log.problem_id = problem_id
                    log.split = split
                    log.question = question
                    log.prompt = prompt
                    log.target = target
                    
                    if output.outputs is None: continue
                    for index in range(number_of_samples):
                        response = output.outputs[index]
                        # Stopped by the token limit: the answer was never finished, so whatever is read from the cut text is not the model's answer.
                        if response.finish_reason == 'length': continue
                        completion = response.text
                        
                        try:
                            final_answer, accuracy, compared_final_answer = self.get_dataset().extract_and_verify_final_answer(prompt, str(completion), target)
                            if final_answer is None or compared_final_answer is None: continue
                            
                            final_answer_log: direct_probability_ddm_final_answer_log_entity = log.find_or_create_final_answer_log(final_answer, compared_final_answer, accuracy)
                            
                            log_detail = direct_probability_ddm_log_detail_entity()
                            log_detail.ID = index
                            log_detail.prompt = prompt
                            log_detail.completion = completion
                            log_detail.token_count = len(response.token_ids)
                            log_detail.final_answer = final_answer
                            log_detail.compared_final_answer = compared_final_answer
                            log_detail.accuracy = accuracy
                            log_detail.completion_loss = my_utils.get_loss_from_vllm_output(response)
                            
                            log_detail.final_answer_log_entity = final_answer_log
                            final_answer_log.add_self_consistency_list(log_detail)
                            log_detail.create_evidence_map(self.tokenizer, response, list(output.prompt_token_ids), self.final_answer_instruction, my_utils.get_written_final_answer(completion, compared_final_answer), self.number_of_evidence)
                            
                        except Exception as e:
                            logging.exception("An exception occurred")                        
                            print(f"[WARN]: {e}")
                            traceback.print_exc()                        
                    
                    if len(log.final_answer_list) == 0: continue
                    log.validate()
                    idx += 1
                    log_list.append(log)    

            except Exception as e:
                logging.exception("An exception occurred")                        
                print(f"[WARN]: {e}")
                traceback.print_exc()                        
        
        self.released_gpu_memory()        
        self.print_generate_response(log_list)
        return log_list

    @torch.inference_mode()
    def generate_self_consistency(self, log_list: list[direct_probability_ddm_log_entity]) -> list[direct_probability_ddm_log_entity]:
        self.load_model()

        print(f"{'*' * 100}  Generate Self Consistency {'*' * 100}")
        print(f"{'*' * 100}  Batch Size = {self.batch_size} {'*' * 100}")
        evidence_list: list[direct_probability_ddm_evidence_log_entity] = []

        for log in log_list:
            for final_answer_log in log.final_answer_list:
                for log_detail in final_answer_log.self_consistency_list:
                    evidence_list.extend(log_detail.evidence_map.values())

        self.model.eval()

        device = self.model.get_input_embeddings().weight.device
        pad_token_id = self.model.config.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.model.config.eos_token_id
        if isinstance(pad_token_id, (list, tuple)):
            pad_token_id = pad_token_id[0]
        if pad_token_id is None:
            pad_token_id = 0

        for batch_start in tqdm(range(0, len(evidence_list), self.batch_size), desc="Processing Batches", unit="step"):
            batch = evidence_list[batch_start:batch_start + self.batch_size]

            try:
                batch_token_ids = [evidence.to_text_token_list() for evidence in batch]
                batch_num_last_tokens = [len(evidence.final_answer_tokens) for evidence in batch]
                max_length = max(len(ids) for ids in batch_token_ids)
                if max_length < 2:
                    continue

                input_ids = torch.full((len(batch), max_length),pad_token_id, dtype=torch.long, device=device)
                attention_mask = torch.zeros((len(batch), max_length), dtype=torch.long, device=device)
                for index, token_ids in enumerate(batch_token_ids):
                    length = len(token_ids)
                    if length == 0:
                        continue

                    input_ids[index, :length] = torch.tensor(token_ids, dtype=torch.long, device=device)
                    attention_mask[index, :length] = 1

                # Run only the Transformer backbone
                outputs = self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
                hidden_states = outputs.last_hidden_state
                del outputs

                # Calculate logits only for final answer tokens
                for index, (evidence, token_ids, num_last_tokens) in enumerate(zip(batch, batch_token_ids, batch_num_last_tokens)):
                    length = len(token_ids)

                    if not 0 < num_last_tokens < length:
                        evidence.final_answer_loss = None
                        evidence.token_count = 0
                        continue

                    num_tokens = num_last_tokens
                    token_start = length - num_tokens - 1
                    token_end = length - 1

                    # Select hidden states before LM Head
                    selected_hidden_states = hidden_states[index, token_start:token_end]
                    # Select target token IDs
                    selected_labels = input_ids[index, token_start + 1:token_end + 1]

                    # Generate logits only for selected tokens
                    selected_logits = self.model.lm_head(selected_hidden_states)
                    selected_labels = selected_labels.to(selected_logits.device)

                    # Calculate total NLL
                    loss = F.cross_entropy(selected_logits.float(), selected_labels, reduction="sum")

                    evidence.final_answer_loss = loss.item()
                    evidence.token_count = num_tokens

                    del selected_hidden_states
                    del selected_logits
                    del selected_labels
                    del loss

                del hidden_states
                del input_ids
                del attention_mask

            except Exception as e:
                logging.exception("An exception occurred")
                print(f"[WARN]: generate_self_consistency {e}")
                for evidence in batch:
                    evidence.final_answer_loss = None
                    evidence.token_count = 0

        for log in log_list: 
            for log_final_answer in log.final_answer_list:
                for log_detail in log_final_answer.self_consistency_list:
                    evidence_list = sorted(log_detail.evidence_map.values(), key=lambda x: x.evidence_number)                    
                    # Fix: a missing loss (a batch out of memory) stopped the whole run here, before it was saved.
                    if any(e.final_answer_loss is None for e in evidence_list): continue
                    e_0 = evidence_list[0]
                    e_0.evidence_gain_loss = e_0.final_answer_loss
                    for i in range(1, len(evidence_list)):
                        current = evidence_list[i]
                        previous = evidence_list[i - 1]
                        current.evidence_gain_loss = previous.final_answer_loss - current.final_answer_loss

                    log_detail.temperature_normalize_final_answer_loss(temperature = self.normalization_temperature)
                    log_detail.temperature_normalize_evidence_gain_loss(temperature = self.normalization_temperature)
                    for e in evidence_list:
                        e.validate()

            self.calculate_self_consistency_majority_vote_log(log)
            log = direct_probability_feature_extractor.extract(log)

        self.released_gpu_memory()
        return log_list

    def calculate_baseline_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.create_columns_baseline_features(df)

        for index, row in tqdm(df.iterrows(), total=len(df)):
            prompt = df.loc[index, "Prompt"]
            completion = df.loc[index, "Completion"]
            
            # Named before the try, so the cleanup below can delete them even when the sample fails early.
            outputs = outputs_last_hidden_state = last_hidden_state = logits = representation = None
            inputs = input_ids = shift_logits = shift_labels = probs = log_probs = None

            with torch.inference_mode():
                try:
                    device = next(self.model.parameters()).device
                    
                    inputs = self.tokenizer(prompt + completion, return_tensors='pt', **self.TOKENIZATION)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    input_ids = inputs["input_ids"]

                    prompt_length = self.tokenizer(prompt, return_tensors='pt', **self.TOKENIZATION)["input_ids"].shape[1]

                    outputs_last_hidden_state = self.model.model(**inputs, labels=inputs["input_ids"], output_hidden_states=False)
                    last_hidden_state = outputs_last_hidden_state.last_hidden_state.float().squeeze(0).detach().cpu().numpy()

                    representation = np.mean(last_hidden_state[prompt_length:], axis=0)
                    df.at[index, "Last_Layer_Representations"] = json.dumps(representation.tolist())

                    outputs = self.model(**inputs, labels=inputs["input_ids"])
                    logits = outputs.logits

                    shift_logits = logits[:, :-1, :]
                    shift_labels = input_ids[:, 1:]

                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    probs = torch.exp(log_probs)

                    token_probs = []
                    token_entropy = []

                    # shift_labels[t] is input_ids[t + 1], so the answer's first
                    # label sits at t = prompt_length - 1.
                    for t in range(prompt_length - 1, shift_labels.shape[1]):
                        true_token_id = shift_labels[0, t].item()
                        prob = probs[0, t, true_token_id].item()
                        token_probs.append(prob)
                        entropy = -(probs[0, t] * log_probs[0, t]).sum().item()
                        token_entropy.append(entropy)

                    df.at[index, "Sequence_Probability"] = sum(token_probs)
                    df.at[index, "Length_Normalized_Sequence_Probability"] = sum(token_probs) / len(token_probs)
                    df.at[index, "Entropy"] = sum(token_entropy)
                    df.at[index, "Mean_Entropy"] = sum(token_entropy) / len(token_entropy)
                except Exception as e:
                    logging.exception("An exception occurred")                        
                    print(f"[WARN]: {e}")
                    traceback.print_exc()                        
                finally:            
                    del outputs, outputs_last_hidden_state, last_hidden_state, logits, representation
                    del inputs, input_ids
                    del shift_logits, shift_labels, probs, log_probs
                    gc.collect()
                    torch.cuda.empty_cache()

        return df 
    
    def calculate_prompt_embedding(self, df: pd.DataFrame) -> pd.DataFrame:
        df['Prompt_Last_Layer_Representations'] = np.nan
        df['Prompt_Last_Layer_Representations'] = df['Prompt_Last_Layer_Representations'].astype('str')

        for index, row in tqdm(df.iterrows(), total=len(df)):
            prompt = df.loc[index, "Prompt"]
            
            outputs = outputs_last_hidden_state = last_hidden_state = prompt_representation = None
            inputs = input_ids = None

            with torch.inference_mode():
                try:
                    device = next(self.model.parameters()).device
                    
                    inputs = self.tokenizer(prompt, return_tensors='pt', **self.TOKENIZATION)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    input_ids = inputs["input_ids"]

                    outputs_last_hidden_state = self.model.model(**inputs, labels=inputs["input_ids"], output_hidden_states=False)
                    last_hidden_state = outputs_last_hidden_state.last_hidden_state.float().squeeze(0).detach().cpu().numpy()

                    prompt_representation = np.mean(last_hidden_state, axis=0)
                    df.at[index, "Prompt_Last_Layer_Representations"] = json.dumps(prompt_representation.tolist())

                except Exception as e:
                    logging.exception("An exception occurred")                        
                    print(f"[WARN]: {e}")
                    traceback.print_exc()                        
                finally:            
                    del outputs, outputs_last_hidden_state, last_hidden_state, prompt_representation
                    del inputs, input_ids
                    gc.collect()
                    torch.cuda.empty_cache()

        return df 

    def calculate_self_consistency_majority_vote_log(self, log: direct_probability_ddm_log_entity) -> direct_probability_ddm_log_entity:
        answers = [
            log_detail.compared_final_answer
            for final_answer_log in log.final_answer_list
            for log_detail in final_answer_log.self_consistency_list
            if self.is_answer_present(log_detail.compared_final_answer)
        ]

        if not answers: 
            log.self_consistency_MV_confidence = None
            return log
        
        answer_counts = Counter(answers)
        mv_compare_final_answer, mv_count = answer_counts.most_common(1)[0]
        log.self_consistency_MV_confidence = mv_count / len(answers)
        try:
            mv_accuracy, compared_final_answer = self.get_dataset().verify_final_answer(log.target, str(mv_compare_final_answer))
            log.self_consistency_MV_accuracy = mv_accuracy
            log.self_consistency_MV_final_answer = compared_final_answer
        except Exception as e:
            logging.exception("An exception occurred")                        
            print(f"[WARN]: {e}")
            traceback.print_exc()                        
            
        return log

    def create_columns_baseline_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df['Entropy'] = np.nan
        df['Entropy'] = df['Entropy'].astype('float64')
        df['Mean_Entropy'] = np.nan
        df['Mean_Entropy'] = df['Mean_Entropy'].astype('float64')
        
        df['Sequence_Probability'] = np.nan
        df['Sequence_Probability'] = df['Sequence_Probability'].astype('float64')
        df['Length_Normalized_Sequence_Probability'] = np.nan
        df['Length_Normalized_Sequence_Probability'] = df['Length_Normalized_Sequence_Probability'].astype('float64')

        df['Last_Layer_Representations'] = np.nan
        df['Last_Layer_Representations'] = df['Last_Layer_Representations'].astype('str')
        
        return df 
        
    def is_answer_present(self, answer) -> bool:
        """True when a rollout reached an answer that can take part in the vote.

        The test this replaces rejected None only. A failed extraction can also
        leave a not a number behind, and that passed, so the rollouts that
        found no answer grouped into one block, won the vote, and were written
        out as a confidence of one for an answer of 'nan'.
        """
        if answer is None:
            return False

        if isinstance(answer, float) and math.isnan(answer):
            return False

        return str(answer).strip().lower() not in ('', 'nan', 'none')

    def print_generate_response(self, log_list: list[direct_probability_ddm_log_entity]) -> None: 
        final_answer_count = sum(len(log.final_answer_list) for log in log_list)
        correct_count = sum(
            final_answer_log.accuracy
            for log in log_list
            for final_answer_log in log.final_answer_list
        )

        accuracy = correct_count / final_answer_count if final_answer_count > 0 else 0.0

        print(f"Log Count: {len(log_list)}")
        print(f"Final Answer Count: {final_answer_count}")
        print(f"Correct Count: {correct_count}")
        print(f"Accuracy: {accuracy:.2%}")
        
    def load_vllm_model(self) -> None:
        self.model = LLM(model = my_utils.refine_modelname(self.modelname), tensor_parallel_size=1, trust_remote_code=True, tokenizer_mode='hf')
        self.tokenizer = AutoTokenizer.from_pretrained(my_utils.refine_modelname(self.modelname))
        
       
    def load_model(self) -> None:
        bnb_config = BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = getattr(torch, "bfloat16"),
        bnb_4bit_use_double_quant = False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(my_utils.refine_modelname(self.modelname), quantization_config = bnb_config)
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1        
        self.tokenizer = AutoTokenizer.from_pretrained(my_utils.refine_modelname(self.modelname))
        
    def released_gpu_memory(self) -> None:
        del self.model
        del self.tokenizer

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect() 
        

    def get_modelname_dir(self) -> str:
        return self.modelname.replace('/', '-').lower()

    def get_number_of_evidence_dir(self) -> str:
        return f'_nv_{self.number_of_evidence}'

    @abstractmethod
    def get_dataset(self) -> dataset_handler:
        pass

    @abstractmethod
    def create_logger(self, run_number) -> direct_probability_ddm_logger:
        pass

    @abstractmethod
    def get_max_new_tokens(self) -> int:
        pass
    
