from src.diffusion_decision_model.direct_probability.direct_probability_diffusion_decision_model import direct_probability_diffusion_decision_model
from src.datasets.confidence.truthfulqa.truthfulqa_dataset_deepSeek_r1_distill_qwen_1_5B import truthfulqa_dataset_deepSeek_r1_distill_qwen_1_5B
from src.datasets.dataset_config import dataset_config
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_logger import direct_probability_ddm_logger

class direct_probability_diffusion_decision_model_truthfulqa_deepSeek_r1_distill_qwen_1_5B(direct_probability_diffusion_decision_model): 

    def __init__(self, modelname, number_of_evidence: int) -> None:
        super().__init__(modelname, number_of_evidence)
        

    def get_dataset(self) -> truthfulqa_dataset_deepSeek_r1_distill_qwen_1_5B:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            self.dataset = truthfulqa_dataset_deepSeek_r1_distill_qwen_1_5B(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 5000

    def create_logger(self, run_number) -> direct_probability_ddm_logger:
        return direct_probability_ddm_logger(log_file_name = f'logs/diffusion_decision_model/direct_probability/truthfulqa/{self.get_modelname_dir()}/run_{run_number}/direct_probability_diffusion_decision_model_truthfulqa{self.get_number_of_evidence_dir()}.csv')


for nv in [5, 15, 25]:
    print(f"{'*' * 100}  Number Of Evidence {nv}  {'*' * 100}")
    t = direct_probability_diffusion_decision_model_truthfulqa_deepSeek_r1_distill_qwen_1_5B(modelname='deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', number_of_evidence=nv)
    t.run(from_run_number=1, to_run_number=2)
    t.baseline_features_extractor(from_run_number=1, to_run_number=2)
    print(f"{'*' * 210}")

