from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import numpy as np
import json 
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity

@dataclass
class distributional_ddm_log_detail_entity:

    ID : Optional[int] = None

    prompt : Optional[str] = None
    completion : Optional[str] = None
    token_count : Optional[int] = None
    final_answer : Optional[str] = None
    compared_final_answer : Optional[str] = None
    accuracy : Optional[bool] = None

    completion_loss : Optional[float] = 0.0
    sequence_probability : Optional[float] = 0.0
    length_normalized_sequence_probability : Optional[float] = 0.0
    mean_entropy : Optional[float] = 0.0
    entropy : Optional[float] = 0.0
    last_layer_representations : Optional[str] = None

    partial_prompt_list: List = field(default_factory=list)
    partial_prompt_tokens_list: List = field(default_factory=list)

    final_answer_log_entity: Optional[distributional_ddm_final_answer_log_entity] = field(default=None,repr=False)
    final_answer_log_on_create: Optional[distributional_ddm_final_answer_log_entity] = field(default=None,repr=False)
    evidence_log_entity: Optional[distributional_ddm_evidence_log_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.ID is None:
            raise Exception('log_detail_ID required')
        
        if self.evidence_log_entity is None:
            raise Exception('evidence_log_entity required')

        if self.final_answer_log_entity is None:
            raise Exception('final_answer_log_entity required')

        if self.final_answer_log_on_create is None:
            raise Exception('final_answer_log_on_create required')

        if self.token_count is None:
            raise Exception('token count required')

        if self.accuracy is None:
            raise Exception('accuracy required')

        if self.compared_final_answer != self.final_answer_log_entity.compared_final_answer:
                raise Exception('final answer is not equal')

    def add_partial_prompt_list(self, tokenizer, response, prompt, prompt_token_ids, number_of_evidence, first_evidence_number = 0): 
        token_ids = response.token_ids 
        token_count = len(response.logprobs)
        # Changed: a rollout made at step k starts from its source's prefix at k/nv, so only
        # nv - k steps are left to cover.  Its continuation was cut into nv parts, so its
        # prefix at step j was k/nv plus j/nv of the rest: deeper than j/nv (0.91 instead of
        # 0.8 at step 4).  Cut into nv - k parts, the prefix at step j is about j/nv again.
        # A response from the question starts at step 0, so its prefixes are as before.
        number_of_parts = number_of_evidence - first_evidence_number
        base = token_count // number_of_parts
        remainder = token_count % number_of_parts
        
        # The list stays indexed by step.  Up to the step the chain starts at, its prefix is
        # its own prompt; a rollout is only drawn at later steps, so these are never used.
        for i in range(0, first_evidence_number + 1):
            self.partial_prompt_list.append(prompt)
            self.partial_prompt_tokens_list.append(prompt_token_ids)
        start = 0
        for i in range(1, number_of_parts):
            group_size = base + (1 if i < remainder else 0)
            partial_prompt_tokens_list = prompt_token_ids + list(token_ids[:start + group_size])
            partial_prompt = tokenizer.decode(partial_prompt_tokens_list, skip_special_tokens=True)

            self.partial_prompt_list.append(partial_prompt)
            self.partial_prompt_tokens_list.append(partial_prompt_tokens_list)
            
            start += group_size

    def get_last_layer_representations_numpy(self) -> np.ndarray: 
        return np.array(json.loads(self.last_layer_representations),dtype=np.float64)
