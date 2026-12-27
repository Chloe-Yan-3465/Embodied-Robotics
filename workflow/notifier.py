"""Standalone mail queue for this run. No Gmail connector or Codex dependency."""
import argparse, datetime as dt, email.utils, fcntl, getpass, hashlib, json, os
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path
import re, smtplib, ssl, sys, tempfile, time

ROOT=Path(__file__).resolve().parent
BOX=ROOT/'mail'
LOG=ROOT/'logs'
NAME='exp3-'+hashlib.sha256(str(ROOT).encode()).hexdigest()[:16]
PRIVATE=Path('/dev/shm')/NAME
AUTH=PRIVATE/'smtp.json'
TARGET=PRIVATE/'recipient'
PROVIDERS={'gmail':'smtp.gmail.com','qq':'smtp.qq.com','163':'smtp.163.com'}
def secure():
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700,exist_ok=True)
    st=PRIVATE.lstat()
    if PRIVATE.is_symlink() or st.st_uid!=os.getuid() or st.st_mode&0o077:
        raise PermissionError('Mail runtime directory must be private')
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def write(p,obj):
    with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        json.dump(obj,f,ensure_ascii=False)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,p)
def mailbox(s):
    if not re.fullmatch(r'[A-Za-z0-9_.+-]+@[a-zA-Z0-9.-]+\.[A-Za-z]{2,}',s):
        raise ValueError('Invalid mailbox')
    return s
class VerifiedSMTP(smtplib.SMTP_SSL):
    """Retry DNS only at connection setup. Enforce the original TLS hostname."""
    def _get_socket(self,host,port,timeout):
        import socket,ipaddress,urllib.request
        try:
            sock=socket.create_connection((host,port),timeout=min(8,timeout))
        except (TimeoutError,socket.gaierror,ConnectionError):
            if host!='smtp.gmail.com':raise
            with urllib.request.urlopen('https://dns.google/resolve?name=smtp.gmail.com&type=A',timeout=10) as f:
                answers=json.load(f).get('Answer',[])
            ip=next(str(a) for x in answers if x.get('type')==1 and (a:=ipaddress.IPv4Address(x['data'])).is_global)
            sock=socket.create_connection((ip,port),timeout=timeout)
        sock.settimeout(timeout)
        return self.context.wrap_socket(sock,server_hostname=host)

def send(auth,r):
    sender=mailbox(auth['sender'])
    dest=mailbox(auth['recipient'])
    m=EmailMessage(policy=SMTP)
    m['From']=sender;m['To']=dest
    m['Subject']=r['subject'];m['Date']=email.utils.formatdate(localtime=True)
    identity=hashlib.sha256((NAME+':'+r['key']).encode()).hexdigest()[:32]
    m['Message-ID']=f"<{identity}@{sender.split('@')[-1]}>"
    m.set_content(r['body']+'\n\n实验三 · '+ROOT.name+'\n事件时间（UTC） '+r['created']+'\n')
    with VerifiedSMTP(PROVIDERS[auth['provider']],465,timeout=25,context=ssl.create_default_context()) as smtp:
        smtp.login(sender,auth['password'])
        refused=smtp.send_message(m,from_addr=sender,to_addrs=[dest])
        if refused:raise RuntimeError('SMTP recipient refused')
    return str(m['Message-ID'])
def configure(provider):
    if not sys.stdin.isatty():raise SystemExit('请在服务器交互式终端输入，授权码不接受命令行参数或管道。')
    dest=mailbox(read(TARGET) if TARGET.exists() else input('收件邮箱：').strip())
    provider=provider or input('发信服务 gmail / qq / 163 [gmail]：').strip().lower() or 'gmail'
    if provider not in PROVIDERS:raise SystemExit('支持 gmail、qq 和 163。')
    sender=dest if provider=='gmail' and dest.lower().endswith('@gmail.com') else mailbox(input('发信邮箱：').strip())
    print('收件地址为',dest,'，发件地址为',sender)
    secret=getpass.getpass('输入应用专用密码或 SMTP 授权码（隐藏输入，不要使用邮箱登录密码）：').strip()
    if provider=='gmail':secret=secret.replace(' ','')
    if not secret:raise SystemExit('空授权码，未修改配置。')
    auth=dict(sender=sender,recipient=dest,provider=provider,password=secret)
    test=dict(subject='实验三 V4｜服务器独立发信测试',key='test-'+str(time.time_ns()),created=utc(),
              body='此邮件由 GPU 服务器上的 Python 程序直接通过 SMTP 发送。训练、评测和提交包完成通知将分别发送。')
    try:identity=send(auth,test)
    except Exception as e:raise SystemExit(f'测试未通过，未保存新授权。{type(e).__name__} {getattr(e,"smtp_code","")}') from None
    write(AUTH,auth)
    write(LOG/'smtp_test.json',dict(id=identity,recorded=utc(),provider=provider))
    print('测试邮件已由 SMTP 服务器接受。授权仅存于本机内存盘，服务会自动接管待发队列。')
def pending():
    return [p for p in sorted(BOX.glob('*.json')) if not p.with_suffix('.sent').exists()]
def poll(now,transport=send):
    if not AUTH.is_file():return 'waiting_for_local_setup'
    auth=read(AUTH)
    for p in pending():
        event=read(p)
        if event['key']!=p.stem or not re.fullmatch(r'(?:0[1-7]|alert)-[A-Za-z0-9_-]+',p.stem):continue
        mark=p.with_suffix('.sent');retry=p.with_suffix('.retry')
        prev=read(retry) if retry.exists() else {}
        if prev.get('next',0)>now and prev.get('generation')==AUTH.stat().st_mtime_ns:continue
        try:identity=transport(auth,event)
        except Exception as exc:
            n=prev.get('attempts',0)+1
            write(retry,dict(attempts=n,error=type(exc).__name__,code=getattr(exc,'smtp_code',None),
                 next=now+min(900,30*(2**min(n-1,5))),generation=AUTH.stat().st_mtime_ns))
            print(utc(),p.stem,'retry',n,type(exc).__name__,flush=True)
            continue
        write(mark,dict(key=p.stem,id=identity,provider=auth['provider'],recorded=utc(),transport='smtp'))
        print(utc(),p.stem,'accepted',flush=True)
    return 'retry_pending' if pending() else 'ready'
def run():
    with (LOG/'notifier.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                state=poll(time.time())
                done=(BOX/'07-submission.sent').is_file() and not pending()
                write(LOG/'notifier_status.json',dict(utc=utc(),state='complete' if done else state,
                      pending=[p.stem for p in pending()],sent=[p.stem for p in sorted(BOX.glob('*.sent'))]))
                if done:
                    AUTH.unlink(missing_ok=True)
                    TARGET.unlink(missing_ok=True)
                    break
            except Exception as exc:print(utc(),'notifier error',type(exc).__name__,flush=True)
            time.sleep(15)
if __name__=='__main__':
    secure()
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['setup','run','status','forget'])
    parser.add_argument('--provider',choices=list(PROVIDERS))
    args=parser.parse_args()
    if args.action=='setup':configure(args.provider)
    if args.action=='run':run()
    if args.action=='status':print((LOG/'notifier_status.json').read_text())
    if args.action=='forget':AUTH.unlink(missing_ok=True)

