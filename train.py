from pathlib import Path
import urllib.request, zipfile, io
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import joblib
ROOT=Path(__file__).resolve().parent
URL='https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
def load_data():
    path=ROOT/'data'/'spam.csv'
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        raw=path.parent/'SMSSpamCollection'
        if not raw.exists():
            with urllib.request.urlopen(URL,timeout=60) as r: blob=r.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                raw.write_bytes(z.read('SMSSpamCollection'))
                if 'readme' in z.namelist(): (path.parent/'uci_readme.txt').write_bytes(z.read('readme'))
        rows=[line.split('\t',1) for line in raw.read_text(encoding='utf-8').splitlines() if '\t' in line]
        pd.DataFrame(rows,columns=['label','message']).to_csv(path,index=False)
    df=pd.read_csv(path).dropna(subset=['label','message'])
    if not set(df.label).issubset({'ham','spam'}): raise ValueError('Unexpected labels')
    df['key']=df.message.str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
    df=df[df.key.ne('')]; df=df[~df.key.isin(df.groupby('key').label.nunique().loc[lambda x:x>1].index)]
    return df.drop_duplicates('key').drop(columns='key')
def split_data(df):
    a,b,c,d=train_test_split(df.message,df.label,test_size=.30,stratify=df.label,random_state=42)
    e,f,g,h=train_test_split(b,d,test_size=.5,stratify=d,random_state=42)
    return a,e,f,c,g,h
def fit_models(x,y,xv,yv):
    models={}
    for name,est in [('Naive Bayes',MultinomialNB()),('Logistic Regression',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))]:
        p=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('classifier',est)])
        p.fit(x,y); models[name]=p
        print(name,'validation spam F1:',f1_score(yv,p.predict(xv),pos_label='spam'))
    return models
def evaluate_save(models,xv,yv,xt,yt):
    name=max(models,key=lambda n:f1_score(yv,models[n].predict(xv),pos_label='spam'))
    p=models[name]; pred=p.predict(xt)
    print('Selected:',name); print(classification_report(yt,pred,zero_division=0)); print(confusion_matrix(yt,pred,labels=['ham','spam']))
    joblib.dump({'model':p,'name':name},ROOT/'model.joblib')
    return p
if __name__=='__main__':
    x,xv,xt,y,yv,yt=split_data(load_data()); evaluate_save(fit_models(x,y,xv,yv),xv,yv,xt,yt)
