# late-invoices-predictor
A Python machine learning project to predict late invoice payments, featuring models implemented from scratch and served through FastAPI.

## The Problem
The project addresses a binary classification problem. Given an invoice and the information available at its issuance, the model estimates the probability that the invoice will be paid late. So we want to predict if an invoice will be paid with a delay or not. So we want to know if 

$$ f(X) \rightarrow P(Y = 1 | X)  $$

where X are the characteristics of the invoice(such as client, date of issuance, amount and so on), Y is the category that we're going to predict, f is the function that we are going to build, so the model. So 

$$ 
Y = 
\begin {cases} 
1 \space \space \text{if the payment is going to be delayed} \\ 
0 \space \space \text{if it is paid in time(included the day of expiration)} 
\end{cases}
$$  



