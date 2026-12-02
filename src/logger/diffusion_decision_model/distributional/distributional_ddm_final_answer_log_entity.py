from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_detail_entity import distributional_ddm_log_detail_entity
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_entity import distributional_ddm_log_entity

@dataclass
class distributional_ddm_final_answer_log_entity:

    ID : Optional[int] = None
    final_answer : Optional[str] = None
    compared_final_answer : Optional[str] = None
    accuracy : Optional[bool] = None
    
    evidence_list: List[distributional_ddm_evidence_log_entity] = field(default_factory=list)
    self_consistency_list: List[distributional_ddm_log_detail_entity] = field(default_factory=list)

    log_entity: Optional[distributional_ddm_log_entity] = field(default=None,repr=False)

    def add_evidence_list(self, evidence_log: distributional_ddm_evidence_log_entity):
        self.evidence_list.append(evidence_log)

    def add_self_consistency_list(self, log_detail: distributional_ddm_log_detail_entity):
        self.self_consistency_list.append(log_detail)

    def find_evidence_log(self, evidence_number: int) -> distributional_ddm_evidence_log_entity:
        result = list(filter(lambda x: x.number == evidence_number , self.evidence_list))
        
        if len(result) == 1:
            return result[0]
        
        return None

    def validate(self): 
        if self.ID is None:
            raise Exception('final_answer_ID is required')

        if self.log_entity is None:
            raise Exception('log_entity is required')

        if self.final_answer is None:
            raise Exception('final answer is required')
        
        if self.evidence_list is None or len(self.evidence_list) == 0:
            raise Exception('evidence list empty')

        if self.self_consistency_list is None or len(self.self_consistency_list) == 0:
            raise Exception('self_consistency list empty')
            
        for e in self.evidence_list: 
            e.validate()

        for e in self.self_consistency_list: 
            e.validate()

