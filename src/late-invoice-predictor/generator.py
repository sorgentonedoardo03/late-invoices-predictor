from dataclasses import dataclass
import math
import numpy as np

@dataclass
class Invoice:
    invoice_amount: float
    payment_terms_days: int 
    customer_late_ratio: float
    customer_avg_delay: float 
    customer_invoice_count: int


class InvoicesGenerator:
    def __init__(self, samples_num:int , seed=432):
        self.samples_num = samples_num
        self.seed = seed
        

    def generate(self)->np.array:
        self.rand_gen = np.random.default_rng(seed=self.seed)
        # we suppose that amounts are distributed with a normal distr. 
        
        for i in range(0,5):
            variance = self.rand_gen.uniform(0,10**5)
            n = self.rand_gen.normal(loc=0.0, scale= variance, size=5)
            n = [np.abs(i) for i in n]
            print(n)



gen = InvoicesGenerator(4)
gen.generate()
