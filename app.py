import streamlit as st
import pandas as pd
import sqlite3, hashlib, secrets, hmac
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape
from io import BytesIO
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='Student AI Dashboard',page_icon='🎓',layout='wide')
def db(): return sqlite3.connect(BASE/'students.db')
def digest(p,s): return hashlib.pbkdf2_hmac('sha256',p.encode(),bytes.fromhex(s),200000).hex()
with db() as c:
    c.execute('CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt TEXT, password TEXT, role TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, username TEXT, name TEXT, roll TEXT, attendance REAL, hours REAL, assignments INTEGER, previous REAL, score REAL, category TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)')
    for u,p,r in [('admin','Admin@123','admin'),('student','Student@123','student')]:
        if not c.execute('SELECT 1 FROM users WHERE username=?',(u,)).fetchone():
            s=secrets.token_hex(16); c.execute('INSERT INTO users VALUES (?,?,?,?)',(u,s,digest(p,s),r))
@st.cache_resource
def train():
    df=pd.read_csv(BASE/'data/student_performance.csv'); X=df.iloc[:,:4]; y=df.final_score
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42)
    m=RandomForestRegressor(n_estimators=150,random_state=42).fit(a,c); pred=m.predict(b)
    return m,mean_absolute_error(d,pred),r2_score(d,pred),list(X.columns)
def pdf(row):
    b=BytesIO(); s=getSampleStyleSheet(); story=[Paragraph('AI Student Performance Report',s['Title'])]
    for k,v in row.items(): story.extend([Paragraph(escape(f'{k}: {v}'),s['BodyText']),Spacer(1,8)])
    story.append(Paragraph('Educational estimate based on synthetic training data.',s['BodyText'])); SimpleDocTemplate(b).build(story); return b.getvalue()
if 'user' not in st.session_state:
    st.title('🎓 Student AI | Sign in'); st.caption('College demonstration portal')
    with st.form('login'):
        u=st.text_input('Username'); p=st.text_input('Password',type='password')
        if st.form_submit_button('Sign in',type='primary'):
            with db() as c: row=c.execute('SELECT salt,password,role FROM users WHERE username=?',(u,)).fetchone()
            if row and hmac.compare_digest(digest(p,row[0]),row[1]):
                st.session_state.user=u; st.session_state.role=row[2]; st.rerun()
            else: st.error('Invalid credentials')
    st.stop()
u=st.session_state.user; admin=st.session_state.role=='admin'
st.sidebar.title('🎓 Student AI'); st.sidebar.write(f'{u} | {st.session_state.role}')
page=st.sidebar.radio('Navigation',['Dashboard','New prediction','Prediction history','About'])
if st.sidebar.button('Logout'): st.session_state.clear(); st.rerun()
m,mae,r2,features=train()
with db() as c: records=pd.read_sql_query('SELECT * FROM records ORDER BY id DESC' if admin else 'SELECT * FROM records WHERE username=? ORDER BY id DESC',c,params=() if admin else (u,))
st.title(page)
if page=='Dashboard':
    a,b,c,d=st.columns(4); a.metric('Saved predictions',len(records)); b.metric('Average score',f'{records.score.mean():.1f}' if len(records) else '—'); c.metric('Model MAE',f'{mae:.2f}'); d.metric('Model R²',f'{r2:.2f}')
    if len(records):
        a,b=st.columns(2)
        with a: st.subheader('Performance categories'); st.bar_chart(records.category.value_counts())
        with b: st.subheader('Prediction trend'); st.line_chart(records.sort_values('id').set_index('id')['score'])
        st.subheader('Recent predictions'); st.dataframe(records[['name','roll','score','category']].head(10),hide_index=True)
    else: st.info('Create a prediction to populate your dashboard.')
elif page=='New prediction':
    with st.form('prediction'):
        a,b=st.columns(2)
        with a:
            name=st.text_input('Student name',max_chars=80); attendance=st.slider('Attendance (%)',45,100,80); hours=st.slider('Daily study hours',0.5,8.0,4.0,0.5)
        with b:
            roll=st.text_input('Roll number',max_chars=30); assignments=st.slider('Assignments completed',0,10,7); previous=st.slider('Previous exam marks',25,95,70)
        if st.form_submit_button('Predict and save',type='primary'):
            if not name.strip() or not roll.strip(): st.error('Enter student name and roll number.')
            else:
                score=round(float(m.predict(pd.DataFrame([[attendance,hours,assignments,previous]],columns=features))[0]),1); category='Needs support' if score<50 else 'Average' if score<70 else 'Good'
                with db() as c: c.execute('INSERT INTO records(username,name,roll,attendance,hours,assignments,previous,score,category) VALUES(?,?,?,?,?,?,?,?,?)',(u,name,roll,attendance,hours,assignments,previous,score,category))
                st.session_state.latest={'Student':name,'Roll':roll,'Attendance':attendance,'Study hours':hours,'Assignments':assignments,'Previous marks':previous,'Predicted score':score,'Category':category}
    if 'latest' in st.session_state:
        result=st.session_state.latest; st.metric('Predicted marks / 100',result['Predicted score']); st.progress(result['Predicted score']/100); st.info(result['Category']); st.download_button('Download PDF report',pdf(result),'student_report.pdf','application/pdf')

elif page=="Prediction history":
    st.dataframe(records, hide_index=True)

    st.download_button(
        "Export CSV",
        records.to_csv(index=False),
        "history.csv",
        "text/csv"
    )

    if admin:
        st.divider()
        st.subheader("Delete Student Record")

        if not records.empty:
            record_id = st.selectbox(
                "Select student record",
                records["id"].tolist(),
                format_func=lambda i: (
                    f"ID: {i} - "
                    + records.loc[
                        records["id"] == i, "name"
                    ].iloc[0]
                )
            )

            confirm = st.checkbox(
                "Confirm permanent deletion"
            )

            if st.button("Delete Record", disabled=not confirm):
                with db() as c:
                    c.execute(
                        "DELETE FROM records WHERE id=?",
                        (int(record_id),)
                    )
                st.rerun()
        else:
            st.info("No records available.")
else:
    st.write('Python • Streamlit • Random Forest Regression • SQLite'); st.write('Admin sees all records; student sees only records saved by their account. Training data is synthetic. Demo credentials are public; do not use real student data.')
st.caption('College demonstration only. Predictions are estimates, not official grades.')
st.markdown("""
<style>
.custom-footer {
    # position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    background-color: #0E1117;
    color: white;
    text-align: center;
    padding: 10px;
    font-size: 16px;
    z-index: 999;
    border-top: 2px solid #00BFFF;
}
</style>

<div class="custom-footer">
    Developed by <b>Anand Singh</b> |
    M.Sc. IT - Semester III |
    AI Project 2026
</div>
""", unsafe_allow_html=True)