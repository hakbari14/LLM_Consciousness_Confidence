from __future__ import annotations
from src.logger.log_entity import log_entity
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import random
from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_detail_entity import distributional_ddm_log_detail_entity

@dataclass
class distributional_ddm_log_entity(log_entity):

    x: Optional[dict] = None
    final_answer_list: List[distributional_ddm_final_answer_log_entity] = field(default_factory=list)

    self_consistency_MV_confidence_evidence_0 : Optional[float] = 0.0
    self_consistency_MV_final_answer_evidence_0 : Optional[str] = None
    self_consistency_MV_accuracy_evidence_0 : Optional[bool] = None

    self_consistency_MV_confidence_evidence_last : Optional[float] = 0.0
    self_consistency_MV_final_answer_evidence_last : Optional[str] = None
    self_consistency_MV_accuracy_evidence_last : Optional[bool] = None


    def add_final_answer_list(self, final_answer_log: distributional_ddm_final_answer_log_entity):
        self.final_answer_list.append(final_answer_log)

    def find_or_create_final_answer_log(self, final_answer: str, compared_final_answer: str, accuracy: bool, number_of_evidence: int) -> distributional_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.compared_final_answer == compared_final_answer , self.final_answer_list))
        
        if len(result) == 1:
            return result[0]
        
        final_answer_log = distributional_ddm_final_answer_log_entity()
        final_answer_log.ID = self.get_next_final_answer_log_ID() 
        final_answer_log.final_answer = final_answer 
        final_answer_log.compared_final_answer = compared_final_answer 
        final_answer_log.accuracy = accuracy 
        final_answer_log.log_entity = self 
        self.add_final_answer_list(final_answer_log)
        
        for i in range(0, number_of_evidence):
            evidence_log = distributional_ddm_evidence_log_entity()
            evidence_log.ID = i 
            evidence_log.number = i 
            evidence_log.final_answer_log_entity = final_answer_log 
            final_answer_log.add_evidence_list(evidence_log)
            
        return final_answer_log

    def find_final_answer_log(self, compared_final_answer: str) -> distributional_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.compared_final_answer == compared_final_answer , self.final_answer_list))
        return result[0] if len(result) == 1 else None

    def find_final_answer_log_by_ID(self, ID: int) -> distributional_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.ID == ID , self.final_answer_list))
        return result[0] if len(result) == 1 else None

    def sample_details(self, number_of_samples: int) -> List[distributional_ddm_log_detail_entity]:
        samples: List[distributional_ddm_log_detail_entity] = []
        
        for final_Answer_log in self.final_answer_list:
            records = final_Answer_log.self_consistency_list
            if not records: continue

            if len(records) >= number_of_samples:
                samples.extend(random.sample(records, k=number_of_samples))
                continue

            result = list(records)
            result.extend(
                random.choices(
                    records,
                    k = number_of_samples - len(records)
                )
            )
            samples.extend(result)

        random.shuffle(samples)
        return samples

    def validate(self): 
        super().validate()

        if self.x is None:
            raise Exception('data x is required')
        
        if self.final_answer_list is None or len(self.final_answer_list) == 0:
            raise Exception('final answer list empty')

        for e in self.final_answer_list: 
            e.validate()

    def get_next_final_answer_log_ID(self) -> int: 
        return max(
            (x.ID for x in self.final_answer_list),
            default=-1
        ) + 1

    def get_next_log_detail_ID(self) -> int: 
        return max(
            x.ID
            for final_answer_log in self.final_answer_list
            for x in final_answer_log.self_consistency_list
        ) + 1
