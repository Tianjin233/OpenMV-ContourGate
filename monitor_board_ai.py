"""Display/log board-computed results. Never runs the neural network on the PC."""
import argparse
import csv
import json
import time
from pathlib import Path
import cv2
from openmv_link import OpenMVLink

ROOT=Path(__file__).resolve().parent

def parse_telemetry(buffer):
    lines=buffer.split('\n');tail=lines.pop();records=[]
    for line in lines:
        if line.startswith('CG3D '):records.append(json.loads(line[5:]))
    return records,tail

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',default='COM3')
    ap.add_argument('--start',action='store_true',help='Restart the current board main.py; recaptures background')
    ap.add_argument('--show',action='store_true',help='Show live camera in an OpenCV window; Q exits')
    ap.add_argument('--seconds',type=float,default=0,help='0 means run until Ctrl+C/Q')
    ap.add_argument('--report',type=Path)
    args=ap.parse_args()
    log_dir=ROOT/'logs'/('board_session_'+time.strftime('%Y%m%d_%H%M%S'))
    log_dir.mkdir(parents=True,exist_ok=True)
    link=OpenMVLink(args.port)
    count=0;frame_reads=0;buffer='';latest=None;started=time.monotonic();statuses={}
    console_file=(log_dir/'console.txt').open('w',encoding='utf-8')
    csv_file=(log_dir/'trajectory.csv').open('w',encoding='utf-8-sig',newline='')
    writer=csv.writer(csv_file)
    writer.writerow(['board_frame','board_ticks_ms','track_id','status','unit','X','Y','Z','raw_depth','gate','quality','fps','processing_us','inference_us'])
    error=None
    try:
        if args.start:link.start_code("exec(open('main.py').read())")
        while not args.seconds or time.monotonic()-started<args.seconds:
            text=link.read_text()
            if text:
                console_file.write(text);buffer+=text
                if 'Traceback' in buffer:raise RuntimeError(buffer)
                rows,buffer=parse_telemetry(buffer)
                for row in rows:
                    latest=row;count+=1;statuses[row['status']]=statuses.get(row['status'],0)+1
                    writer.writerow([row['frame'],row['ticks_ms'],row['track_id'],row['status'],row['unit'],
                        *(row['xyz'] or ('','','')),row['raw_depth'],row['gate'],row['quality'],row['fps'],row['processing_us'],row['inference_us']])
                    if count%10==1:print(json.dumps(row,ensure_ascii=False),flush=True)
            gray=link.read_frame()
            if gray is not None:
                frame_reads+=1
                if args.show:
                    preview=cv2.resize(gray,(640,480))
                    status=latest['status'] if latest else 'STARTING'
                    cv2.putText(preview,'BOARD AI | '+status,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.65,255,2)
                    if latest and latest['xyz']:
                        label='X %.3f Y %.3f Z %.3f [%s]'%(*latest['xyz'],latest['unit'])
                        cv2.putText(preview,label,(12,454),cv2.FONT_HERSHEY_SIMPLEX,.5,255,1)
                    cv2.imshow('OpenMV standalone ContourGate (Q exits)',preview)
                    if cv2.waitKey(1)&255 in (ord('q'),27):break
            if count==0 and time.monotonic()-started>12:
                raise RuntimeError('No board AI telemetry. Start with --start after deployment.')
            time.sleep(.01)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        error=str(exc)
        raise
    finally:
        link.close();console_file.close();csv_file.close()
        if args.show:cv2.destroyAllWindows()
        report={'telemetry_records':count,'framebuffer_reads':frame_reads,'statuses':statuses,
                'elapsed_seconds':time.monotonic()-started,'last_record':latest,'error':error,
                'log_directory':str(log_dir),'computation':'All network and tracking computation on OpenMV; PC receives only images/telemetry.'}
        (log_dir/'session.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        if args.report:args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('LOG '+str(log_dir),flush=True)
    if count==0:raise RuntimeError('No valid AI output received')

if __name__=='__main__':main()
