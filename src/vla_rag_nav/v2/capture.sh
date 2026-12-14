. ~/work/env.sh
python - <<'P'
import re,os
R=os.path.expanduser('~/work/ws/src/vla_rag_nav');r=open(R+'/models/nara.sdf').read().replace('MESHDIR',R+'/models/nara_meshes')
s=re.search(r'<sensor name="rgbd".*?</sensor>',r,re.S).group(0).replace('<update_rate>2<','<update_rate>4<')
s+=''.join(re.findall(r'<visual.*?</visual>',r.split('<link name="wheel_l">')[0],re.S))  # o corpo da cadeira aparece na imagem, como no robo
w=open(R+'/worlds/small_house.sdf').read().replace('>ogre2<','>ogre<')
open('/tmp/cap.sdf','w').write(w.replace('</world>',f'<model name="cam_rig"><static>true</static><link name="l">{s}</link></model></world>'))
P
gz sim -s -r -v 1 /tmp/cap.sdf > /tmp/capgz.log 2>&1 &
sleep 25
ros2 run ros_gz_bridge parameter_bridge /world/small_house/set_pose@ros_gz_interfaces/srv/SetEntityPose /rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image /rgbd/depth_image@sensor_msgs/msg/Image[gz.msgs.Image > /tmp/capbr.log 2>&1 &
sleep 4; python ~/work/ws/src/vla_rag_nav/v2/capture.py > /tmp/cap.log 2>&1; pkill -f 'gz sim'; pkill -f parameter_bridge
