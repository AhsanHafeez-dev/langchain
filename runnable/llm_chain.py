import random
class Naklillm:
    def __init__(self):
        print("llm created")
    
    def predict(self,prompt):
        responses=['hello','hi','how are you',prompt]
        print(responses)
        return random.choice(responses)

class NakliPrompt:
    def __init__(self,template,input_variables):
        self.template=template
        self.input_variables=input_variables
    def format(self,dic):
        
        self.template= self.template.format(**dic)
        return self.template

class NakliChain:
    def __init__(self,llm,template):
        self.llm=llm
        self.template=template 
    
    def run(self,input_dic):
        
        prompt=self.template.format(input_dic)
        return llm.predict(prompt)

template=NakliPrompt(template='assalam {name}',input_variables=['name'])


llm=Naklillm()
# prediction=llm.predict(a.fomat({'name':'ahsan'}))    
# print(prediction)

chain=NakliChain(llm,template)
print(chain.run({'name':'ahsan'}))