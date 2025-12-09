import random
from abc import abstractmethod,ABC

class Runnable(ABC):
    @abstractmethod
    def invoke(input_data):
        pass
class Naklillm(Runnable):
    def __init__(self):
        print("llm created")
    
    def invoke(self,prompt,abc=''):
        responses=['hello','hi','how are you',prompt]
        print(responses)
        # return random.choice(responses)
        return {'name':'ahsan'}

class NakliPrompt(Runnable):
    def __init__(self,template,input_variables):
        self.template=template
        self.input_variables=input_variables
    def invoke(self,dic):
        
        return self.template.format(**dic)
        

class NakliChain(Runnable):
    def __init__(self,runnables,abc=''):
        self.ruunables=runnables
        
    
    def invoke(self,input_dic):
        
        for ruunable in self.ruunables:
            
            input_dic=ruunable.invoke(input_dic)
        return input_dic

template=NakliPrompt(template='assalam {name}',input_variables=['name'])



llm=Naklillm()
# prediction=llm.predict(a.fomat({'name':'ahsan'}))    
# print(prediction)

chain=NakliChain([template,llm,template,llm])
chain2=NakliChain([template,llm,template,llm])
chain3=NakliChain([chain,chain2])
print(chain3.invoke({'name':'ahsan'}))