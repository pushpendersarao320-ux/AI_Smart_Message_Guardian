from pathlib import Path
import streamlit as st
import joblib
st.set_page_config(page_title='AI Smart Message Guardian',page_icon='🛡️')
st.title('🛡️ AI Smart Message Guardian')
st.caption('English SMS spam detection • Machine Learning + NLP')
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent/'model.joblib')
try: bundle=load_model()
except FileNotFoundError:
    st.error('Model missing. Run the notebook or python train.py and upload model.joblib.'); st.stop()
st.sidebar.write('Model: '+bundle['name'])
samples={'Custom':'','Prize':'Congratulations! You won a free prize. Claim now!','College':'Tomorrow class starts at 10 AM.','Bank warning':'Urgent! Share your OTP to unlock your account.'}
choice=st.selectbox('Choose a sample',list(samples))
message=st.text_area('Enter message',value=samples[choice],key='message_'+choice,max_chars=5000)
if st.button('Analyze message',type='primary'):
    if not message.strip(): st.warning('Enter a message first.')
    else:
        model=bundle['model']; label=model.predict([message])[0]; score=float(model.predict_proba([message])[0][list(model.classes_).index('spam')])
        if label=='spam': st.warning('Potential spam — verify independently.')
        else: st.info('Predicted normal — not a guarantee of safety.')
        st.metric('Model spam score',f'{score:.1%}'); st.progress(score)
        st.caption('Uncalibrated model score, not a verified probability of fraud.')
st.markdown('**Safety:** Never share OTPs or passwords. Verify unexpected requests using official contact details.')
st.caption('Educational model trained on historical English SMS. Do not paste private or sensitive messages. No message storage is implemented by this app.')
