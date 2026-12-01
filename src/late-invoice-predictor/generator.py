from dataclasses import dataclass
from typing import Literal
import numpy as np

type Target = Literal[0,1]

@dataclass
class Invoice:
    invoice_amount: float
    payment_terms_days: int # will be a float when scaled, python allow this
    customer_late_ratio: float
    customer_avg_delay: float 
    customer_invoice_count: int
    late_payment: int = -1


class InvoicesGenerator:
    def __init__(self, samples_num:int , seed=32):
        self.samples_num = samples_num
        self.seed = seed
        self.rand_gen = np.random.default_rng(seed=self.seed)
        

    def generate(self)->list[Invoice]:
        # we suppose that amounts are distributed with a lognormal distr. 
        desired_average = 1000
        desired_std = 500
        # now we calculate the parameters of the normal dist which will generate the lognorm
        variance = np.log(1 + desired_std**2 / (desired_average ** 2))
        avg = np.log(desired_average) - variance / 2
        invoice_amounts =np.array( self.rand_gen.lognormal(mean=avg,sigma=np.sqrt(variance),size=self.samples_num) )
        # some statistics about generated amounts
        print("MEDIAN: \t" + str(np.median(invoice_amounts)))
        print("AVERAGE: \t"+ str(np.average(invoice_amounts)))
        print("STD DEV: \t"+ str(np.sqrt(np.var(invoice_amounts))))
        print("MAX: \t\t"+ str(np.max(invoice_amounts)))
        print("MIN: \t\t"+ str(np.min(invoice_amounts)))
        #choice between 15,30,45,60 days 
        term_days = self.rand_gen.choice([15,30,45,60],size=self.samples_num) 
        customer_late_ratio = self.rand_gen.beta(a=2,b=5, size= self.samples_num)
        customer_avg_delay = self.rand_gen.gamma(size=self.samples_num, shape=2, scale=3)
        customer_invoice_count = self.rand_gen.poisson(lam=20, size=self.samples_num)

        gen_invoices = [
            Invoice(invoice_amount=invoice_amounts[i], payment_terms_days=term_days[i], customer_late_ratio= customer_late_ratio[i],customer_avg_delay=customer_avg_delay[i],customer_invoice_count=customer_invoice_count[i]) 
            for i in range(0, self.samples_num)
            ]
    
        # now we are going to scale the features for each generated invoice 
        # so that we can generate the target by building a simple  model that assign a value to the target that make sense
        gen_invoices_scaled = [
            Invoice(
                invoice_amount=(x.invoice_amount -1000)/500,
                payment_terms_days = (x.payment_terms_days - 30)/15,
                customer_late_ratio= x.customer_late_ratio,
                customer_avg_delay=(x.customer_avg_delay-6)/3,
                #these other values does not influnce our model:
                customer_invoice_count=x.customer_invoice_count
            )
            for x in gen_invoices
        ]

        # matrix for target calculation 
        gen_invoices_final = np.column_stack((
            np.array([x.invoice_amount for x in gen_invoices_scaled]),
            np.array([x.payment_terms_days for x in gen_invoices_scaled]),
            np.array([x.customer_late_ratio for x in gen_invoices_scaled]),
            np.array([x.customer_avg_delay for x  in gen_invoices_scaled]), 
        ))
        

        # now we have scaled predictors, let's predict P(Y=1 | X), Y=1 means late payment of invoice, Y=0 regular payment
        # the target is a Bernoulli distribution. The model used to predict that prob. is the lin. regression and a sigmoid function 
        # to set the result between 0 and 1(a probability). sigmoid: 1/1+e^-z. Our coefficients: 
        
        # a_0 =  -2.0 # base risk(intercept) 
        # a_1 = 0.15 # larger amounts raises the risk 
        # a_2 =  0.4 
        # a_3 = -0.10 # more time to pay reduces the risk
        # a_4 = 0.4 # more delays in the history raises the risk 

        #coefficients vector
        b = np.array([0.15, -0.10, 2.0, 0.40])

        # calulating P(Y=1 | X) for each observation(generated invoice)
        temp = gen_invoices_final @ b + (-2.0)
        # applying the sigmoid:
        prob = 1/(1 + np.exp(-temp)) 
        # generating classes(1 or 0) with a Bernoulli(so a Binomial with n=1)
        target = self.rand_gen.binomial(1, p=prob) #binomial it's a numpy function so a np array can be passed

        for invoice, y in zip(gen_invoices, target, strict=True):
            invoice.late_payment = int(y)
        
        return gen_invoices


    def generate_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        data = self.generate()

        X = np.array([
            [
                x.invoice_amount,
                x.payment_terms_days,
                x.customer_late_ratio,
                x.customer_avg_delay
            ]
            for x in data
        ], dtype=np.float64)

        # Feature scaling
        X[:, 0] = (X[:, 0] - 1000) / 500
        X[:, 1] = (X[:, 1] - 30) / 15
        X[:, 2] = (X[:, 2] - 2/7) / np.sqrt(10/392) 
        X[:, 3] = (X[:, 3] - 6) / 3

        
        y = np.fromiter(
            (x.late_payment for x in data), # creates a generator, more efficient than creating a list in memory
            dtype=np.int8,
            count=len(data)
        )

        return X, y









