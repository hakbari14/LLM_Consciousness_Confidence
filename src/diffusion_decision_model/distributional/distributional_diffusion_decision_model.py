from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)
from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_entity import distributional_ddm_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_detail_entity import distributional_ddm_log_detail_entity
from src.diffusion_decision_model.distributional.distributional_ddm_prompt_entity import distributional_ddm_prompt_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_logger import distributional_ddm_logger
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

logging.basicConfig(
    filename="error.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)        


class distributional_diffusion_decision_model(ABC): 

    # A prompt is chat template text and already carries the model's start and turn tokens.
    # They are to be read as those tokens (tokenizer_mode 'hf'; vLLM's own Mistral tokenizer
    # reads "[INST]" as plain characters) and no second start token is to be put in front.
    TOKENIZATION = {'add_special_tokens': False}

    def __init__(self, modelname: str, number_of_evidence: int) -> None:
        self.modelname = modelname
        self.number_of_evidence = number_of_evidence

        if self.modelname is None:
            raise Exception('modelname is required')
        if self.number_of_evidence is None:
            raise Exception('number of evidence is required')
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = None
        

    def run(self, from_run_number: int , to_run_number: int) -> None:
        self.model = LLM(model=self.modelname, tensor_parallel_size=1, trust_remote_code=True, tokenizer_mode='hf')
        self.tokenizer = AutoTokenizer.from_pretrained(self.modelname)
        
        print(f"{'*' * 100}  {self.modelname}  {'*' * 100}")
        for run_number in range(from_run_number,to_run_number):
            print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
            
            number_of_samples: int = 10
            log_list: list[distributional_ddm_log_entity] = self.generate_response(number_of_samples = number_of_samples)
            log_list = self.generate_self_consistency(log_list, number_of_samples = number_of_samples)
            
            logger = self.create_logger(run_number)
            logger.add_to_buffer_list(log_list)
            logger.write_to_log_file()
            
            print(f"{'*' * 210}")
            
        self.released_gpu_memory()

    def baseline_features_extractor(self, from_run_number: int , to_run_number: int) -> None:
        bnb_config = BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = getattr(torch, "bfloat16"),
        bnb_4bit_use_double_quant = False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(self.modelname, quantization_config = bnb_config)
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1        
        self.tokenizer = AutoTokenizer.from_pretrained(self.modelname)

        print(f"{'*' * 100}  {self.modelname}  {'*' * 100}")
        for run_number in range(from_run_number,to_run_number):
            print(f"{'*' * 100}  Run Number {run_number}  {'*' * 100}")
            logger = self.create_logger(run_number)
            df = pd.read_csv(logger.get_samples_log_file_name())
           
            df = self.calculate_baseline_features(df)
            
            df.to_csv(logger.get_samples_log_file_name(), index=False)            
            print(f"{'*' * 210}")
            
        self.released_gpu_memory()

    @torch.inference_mode()
    def generate_response(self, number_of_samples: int, batch_size: int = 128) -> list[distributional_ddm_log_entity]: 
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
        
        log_list: list[distributional_ddm_log_entity] = []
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
                    
                    log = distributional_ddm_log_entity()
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
                            
                            final_answer_log: distributional_ddm_final_answer_log_entity = log.find_or_create_final_answer_log(final_answer, compared_final_answer, accuracy, number_of_evidence= self.number_of_evidence)
                            evidence_log: distributional_ddm_evidence_log_entity = final_answer_log.find_evidence_log(evidence_number = 0)
                            
                            log_detail = distributional_ddm_log_detail_entity()
                            log_detail.ID = index
                            log_detail.prompt = prompt
                            log_detail.completion = completion
                            log_detail.token_count = len(response.token_ids)
                            log_detail.final_answer = final_answer
                            log_detail.compared_final_answer = compared_final_answer
                            log_detail.accuracy = accuracy
                            log_detail.completion_loss = my_utils.get_loss_from_vllm_output(response)
                            
                            log_detail.final_answer_log_entity = final_answer_log
                            log_detail.final_answer_log_on_create = final_answer_log
                            final_answer_log.add_self_consistency_list(log_detail)
                            log_detail.evidence_log_entity = evidence_log
                            
                            log_detail.add_partial_prompt_list(self.tokenizer, response, prompt, list(output.prompt_token_ids), self.number_of_evidence)
                            
                            
                        except Exception as e:
                            logging.exception("An exception occurred")                        
                            print(f"[WARN]: {e}")
                            traceback.print_exc()                        
                    
                    if len(log.final_answer_list) == 0: continue
                    # Added: step 0 had no prob and no loss, so both stayed 0.0 and the
                    # evidence gain at step 1 was prob(1) - 0.
                    log = self.calculate_first_evidence_prob_loss(log)
                    log.validate()
                    idx += 1
                    log_list.append(log)    

            except Exception as e:
                logging.exception("An exception occurred")                        
                print(f"[WARN]: {e}")
                traceback.print_exc()                        
        
        self.print_generate_response(log_list)
        return log_list

    @torch.inference_mode()
    def generate_self_consistency(self, log_list: list[distributional_ddm_log_entity], number_of_samples: int) -> list[distributional_ddm_log_entity]: 
        print(f"{'*' * 100}  Generate Self Consistency {'*' * 100}")
        
        for evidence_number in range(1, self.number_of_evidence):
            print(f"{'*' * 100}  Evidence Number {evidence_number} {'*' * 100}")
            prompt_list: list[distributional_ddm_prompt_entity] = []
            for log in log_list: 
                samples_list: list[distributional_ddm_log_detail_entity] = log.sample_details(number_of_samples = number_of_samples)
                for sample in samples_list:
                    prompt_entity = distributional_ddm_prompt_entity()
                    prompt_entity.sample = sample
                    prompt_entity.evidence_number = evidence_number
                    prompt_entity.partial_prompt = sample.partial_prompt_list[evidence_number]
                    prompt_entity.partial_prompt_tokens = sample.partial_prompt_tokens_list[evidence_number]
                    prompt_list.append(prompt_entity)
        
            batch_size = 128
            sampling_params = SamplingParams(
                    max_tokens=self.get_max_new_tokens(), 
                    temperature=1.0, 
                    n = 1, 
                    top_p= 0.9, 
                    top_k=50, 
                    logprobs=1
                )
            
            for i in tqdm(range(0, len(prompt_list), batch_size), desc="Processing Batches", unit="step"):
                batch: list[distributional_ddm_prompt_entity] = prompt_list[i : i + batch_size]        

                try:
                    token_prompt_list = [{'prompt_token_ids': prompt_entity.partial_prompt_tokens} for prompt_entity in batch]
                    outputs = self.model.generate(token_prompt_list, sampling_params, use_tqdm=False)
                    for j, output in enumerate(outputs):
                        if output.outputs is None: continue
                        prompt_entity = batch[j]
                        log = prompt_entity.sample.final_answer_log_entity.log_entity
                                            
                        response = output.outputs[0]
                        # Added: the same check as step 0.  A rollout stopped by the token limit
                        # never finished, so an answer read from its cut text is not the model's.
                        # Skipped, it counts as a continuation that did not come back.
                        if response.finish_reason == 'length': continue
                        completion = response.text

                        try:
                            log_detail = distributional_ddm_log_detail_entity()
                            
                            log_detail.ID = log.get_next_log_detail_ID()
                            log_detail.prompt = prompt_entity.partial_prompt
                            log_detail.completion = completion
                            log_detail.token_count = len(response.token_ids)
                            log_detail.completion_loss = my_utils.get_loss_from_vllm_output(response)

                            # Changed: the answer is read from the whole reasoning, the prefix this rollout was given
                            # plus its continuation, as it is for step 0.  A late prefix can already hold the answer
                            # (after </think>), and the continuation alone then has none and was dropped as unreadable.
                            question_length = len(self.tokenizer(log.prompt, **self.TOKENIZATION)['input_ids'])
                            reasoning = self.tokenizer.decode(prompt_entity.partial_prompt_tokens[question_length:] + list(response.token_ids), skip_special_tokens=True)
                            final_answer, accuracy, compared_final_answer = self.get_dataset().extract_and_verify_final_answer(log.prompt, reasoning, log.target)
                            if final_answer is None or compared_final_answer is None: continue
                            
                            log_detail.final_answer = final_answer
                            log_detail.compared_final_answer = compared_final_answer
                            log_detail.accuracy = accuracy
                            
                            final_answer_log = log.find_final_answer_log(compared_final_answer)
                            if final_answer_log is None: continue
                            
                            log_detail.final_answer_log_entity = final_answer_log
                            log_detail.final_answer_log_on_create = prompt_entity.sample.final_answer_log_entity
                            
                            log_detail.evidence_log_entity = final_answer_log.find_evidence_log(prompt_entity.evidence_number)
                            # Changed: the step the rollout starts at is passed, so its continuation is cut into the
                            # nv - k parts that are left (see add_partial_prompt_list).
                            log_detail.add_partial_prompt_list(self.tokenizer, response, prompt_entity.partial_prompt, list(output.prompt_token_ids), self.number_of_evidence, prompt_entity.evidence_number)
                            
                            final_answer_log.add_self_consistency_list(log_detail)

                        except Exception as e:
                            log_detail.accuracy = False
                            logging.exception("An exception occurred")                        
                            print(f"[WARN]: generate_self_consistency {e}")
                            traceback.print_exc()                        

                except Exception as e:
                    logging.exception("An exception occurred")                        
                    print(f"[WARN]: generate_self_consistency {e}")
                    traceback.print_exc()                        

            for log in log_list: 
                log = self.calculate_final_answer_prob_loss(log, evidence_number, number_of_samples)
                log = self.calculate_cross_answer_attraction(log, evidence_number, number_of_samples)
            
        for log in log_list: 
            for log_final_answer in log.final_answer_list:
                for i in range(1, len(log_final_answer.evidence_list)):
                    current = log_final_answer.evidence_list[i]
                    previous = log_final_answer.evidence_list[i - 1]
                    current.evidence_gain = current.final_answer_prob - previous.final_answer_prob
                    current.evidence_gain_loss = previous.final_answer_loss - current.final_answer_loss
                    current.attraction_gain = current.cross_answer_attraction - previous.cross_answer_attraction
            self.calculate_self_consistency_majority_vote_first_evidence_log(log)
            self.calculate_self_consistency_majority_vote_last_evidence_log(log)

        return log_list

    def calculate_baseline_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.create_columns_baseline_features(df)

        number_of_samples: int = 10
        # Changed: only the step 0 responses are scored.  A rollout's Completion is just the
        # continuation after a prefix, so its loss and entropy describe a shorter, different
        # text; 90% of the scored rows were rollouts, and 38% of the answers had no step 0
        # response among them.  An answer has at most ten step 0 responses, so all are taken.
        first_evidence_df = df[df["Evidence_ID"] == 0]
        sampled_df = (
            first_evidence_df.groupby(
                ["Sample_ID", "Final_Answer_Log_ID"],
                group_keys=False
            ).apply(lambda group: group.sample(n = min(number_of_samples, len(group)), replace=False))
        )

        for index, row in tqdm(sampled_df.iterrows(), total=len(sampled_df)):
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
    
    def calculate_first_evidence_prob_loss(self, log: distributional_ddm_log_entity) -> distributional_ddm_log_entity:
        """Added: step 0's prob is the answer's share of the question's readable responses,
        its self consistency, and its loss is their mean loss.  Before any rollout, every
        record in an answer's list is a step 0 response."""
        readable_count = sum(len(final_answer_log.self_consistency_list) for final_answer_log in log.final_answer_list)
        for final_answer_log in log.final_answer_list:
            evidence_log = final_answer_log.find_evidence_log(evidence_number = 0)
            evidence_log.final_answer_prob = len(final_answer_log.self_consistency_list) / readable_count
            losses = [x.completion_loss for x in final_answer_log.self_consistency_list if x.completion_loss is not None]
            evidence_log.final_answer_loss = float(np.mean(losses)) if losses else np.nan

        return log

    def calculate_final_answer_prob_loss(self, log: distributional_ddm_log_entity, evidence_number: int, number_of_samples: int) -> distributional_ddm_log_entity:
        detail_list: list[distributional_ddm_log_detail_entity] = []
        for final_answer_log in log.final_answer_list:
            for log_detail in final_answer_log.self_consistency_list:
                evidence = log_detail.evidence_log_entity
                if evidence.number == evidence_number:
                    detail_list.append(log_detail)
            
        final_answer_groups = defaultdict(list)
        for log_detail in detail_list:
            final_answer_groups[log_detail.final_answer_log_on_create.ID].append(log_detail)
        
        # Changed: every answer is visited, not only those with a group above.  An answer whose
        # ten continuations were all dropped kept loss 0.0, which reads as a measured loss;
        # it is now missing (nan), and its prob is 0, since none came back.
        for final_answer_log in log.final_answer_list:
            evidence_log = final_answer_log.find_evidence_log(evidence_number)
            if evidence_log is None: continue
            detail_list = final_answer_groups.get(final_answer_log.ID, [])

            # Changed: prob counts only the continuations that came back to this answer.  It
            # counted every continuation that reached any known answer, so it measured how
            # often a rollout was readable, not whether the answer's reasoning holds.
            returned_list = [x for x in detail_list if x.final_answer_log_entity.ID == final_answer_log.ID]
            evidence_log.final_answer_prob = len(returned_list) / number_of_samples
            losses = [
                x.completion_loss
                for x in detail_list
                if x.completion_loss is not None
            ]
            evidence_log.final_answer_loss = float(np.mean(losses)) if losses else np.nan

        return log
    
    def calculate_cross_answer_attraction(self, log: distributional_ddm_log_entity, evidence_number: int, number_of_samples: int) -> distributional_ddm_log_entity:
        detail_list: list[distributional_ddm_log_detail_entity] = []
        for final_answer_log in log.final_answer_list:
            for log_detail in final_answer_log.self_consistency_list:
                if log_detail.final_answer_log_on_create.ID == log_detail.final_answer_log_entity.ID: 
                    continue
                    
                evidence = log_detail.evidence_log_entity
                if evidence.number == evidence_number:
                    detail_list.append(log_detail)
                
        final_answer_groups = defaultdict(list)
        for log_detail in detail_list:
            final_answer_groups[log_detail.final_answer_log_entity.ID].append(log_detail)

        for final_answer_ID, detail_list in final_answer_groups.items():
            final_answer_log = log.find_final_answer_log_by_ID(final_answer_ID)
            evidence_log = final_answer_log.find_evidence_log(evidence_number)
            if evidence_log is None: continue
            
            evidence_log.cross_answer_attraction = len(detail_list) / (number_of_samples * len(log.final_answer_list))

        return log
    
    def calculate_self_consistency_majority_vote_first_evidence_log(self, log: distributional_ddm_log_entity) -> distributional_ddm_log_entity:
        answers = [
            log_detail.compared_final_answer
            for final_answer_log in log.final_answer_list
            for log_detail in final_answer_log.self_consistency_list
            if self.is_answer_present(log_detail.compared_final_answer) and log_detail.evidence_log_entity.number == 0
        ]

        if not answers: 
            # Not one rollout reached a readable answer, so there is no vote to
            # report. Leave it empty rather than zero, which would be read back
            # as a confidence that was measured and found to be nothing.
            log.self_consistency_MV_confidence_evidence_0 = None
            return log
        
        answer_counts = Counter(answers)
        mv_compare_final_answer, mv_count = answer_counts.most_common(1)[0]
        log.self_consistency_MV_confidence_evidence_0 = mv_count / len(answers)
        try:
            mv_accuracy, compared_final_answer = self.get_dataset().verify_final_answer(log.target, str(mv_compare_final_answer))
            log.self_consistency_MV_accuracy_evidence_0 = mv_accuracy
            log.self_consistency_MV_final_answer_evidence_0 = compared_final_answer
        except Exception as e:
            logging.exception("An exception occurred")                        
            print(f"[WARN]: {e}")
            traceback.print_exc()                        
            
        return log

    def calculate_self_consistency_majority_vote_last_evidence_log(self, log: distributional_ddm_log_entity) -> distributional_ddm_log_entity:
        answers = [
            log_detail.compared_final_answer
            for final_answer_log in log.final_answer_list
            for log_detail in final_answer_log.self_consistency_list
            if self.is_answer_present(log_detail.compared_final_answer) and log_detail.evidence_log_entity.number == (self.number_of_evidence - 1)
        ]
        
        if not answers: 
            log.self_consistency_MV_confidence_evidence_last = None
            return log
        
        answer_counts = Counter(answers)
        mv_compare_final_answer, mv_count = answer_counts.most_common(1)[0]
        log.self_consistency_MV_confidence_evidence_last = mv_count / len(answers)
        try:
            mv_accuracy, compared_final_answer = self.get_dataset().verify_final_answer(log.target, str(mv_compare_final_answer))
            log.self_consistency_MV_accuracy_evidence_last = mv_accuracy
            log.self_consistency_MV_final_answer_evidence_last = compared_final_answer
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

    def print_generate_response(self, log_list: list[distributional_ddm_log_entity]) -> None: 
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
    def create_logger(self, run_number) -> distributional_ddm_logger:
        pass

    @abstractmethod
    def get_max_new_tokens(self) -> int:
        pass
    
