"""Gazebo (sem interface por padrao) + ponte ROS + TF estatico + Nav2 com AMCL."""
import os, tempfile
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from vla_rag_nav.geometry import ROBOT, BASE


def setup(ctx):
    sh = get_package_share_directory('vla_rag_nav')
    engine = LaunchConfiguration('engine').perform(ctx)
    gui = LaunchConfiguration('gui').perform(ctx) == 'true'
    rviz = LaunchConfiguration('rviz').perform(ctx) == 'true'
    wpath = LaunchConfiguration('world').perform(ctx) or os.path.join(sh, 'worlds', 'small_house.sdf')
    mdir = LaunchConfiguration('maps').perform(ctx) or os.path.join(sh, 'maps')
    world = open(wpath).read()
    world = world.replace('<render_engine>ogre2</render_engine>', f'<render_engine>{engine}</render_engine>')
    r = tempfile.NamedTemporaryFile('w', suffix='.sdf', delete=False)
    rsdf = open(f"{sh}/models/{ROBOT['sdf']}").read().replace('MESHDIR', f'{sh}/models/nara_meshes')
    if LaunchConfiguration('camera').perform(ctx) == 'false':   # ensaios só de navegação: sem câmera RGB-D (menos renderização na CPU)
        import re; rsdf = re.sub(r'<sensor name="rgbd".*?</sensor>', '', rsdf, flags=re.S)
    r.write(rsdf); r.close()
    robot = f"<include><uri>file://{r.name}</uri><name>{ROBOT['model']}</name><pose>-1 0 0.02 0 0 0</pose></include>"
    f = tempfile.NamedTemporaryFile('w', suffix='.sdf', delete=False)
    f.write(world.replace('</world>', robot + '</world>')); f.close()
    T = {'use_sim_time': True}
    prof = LaunchConfiguration('profile').perform(ctx); real = prof in ('real', 'real_re')
    P = os.path.join(sh, 'config', {'real': 'nav2_nara_real.yaml', 'real_re': 'nav2_nara_real_re.yaml'}.get(prof, ROBOT['nav2']))

    def tf(xyz, rpy, child):
        return Node(package='tf2_ros', executable='static_transform_publisher', arguments=[
            '--x', xyz[0], '--y', xyz[1], '--z', xyz[2], '--roll', rpy[0], '--pitch', rpy[1], '--yaw', rpy[2],
            '--frame-id', BASE, '--child-frame-id', child], parameters=[T])
    nav = [('nav2_amcl', 'amcl'), ('nav2_controller', 'controller_server'), ('nav2_planner', 'planner_server'),
           ('nav2_behaviors', 'behavior_server'), ('nav2_bt_navigator', 'bt_navigator')]
    extra = ['map_nav_server'] if ROBOT['footprint'] else []
    nodes = [
        ExecuteProcess(cmd=['gz', 'sim', '-r', '-v', '1'] + ([] if gui else ['-s']) + [f.name], output='log'),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             parameters=[{'config_file': os.path.join(sh, 'config', 'bridge.yaml')}, T]),
        tf(tuple(map(str, ROBOT['lidar'][1])), ('0', '0', '0'), ROBOT['lidar'][0]),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[{'yaml_filename': os.path.join(mdir, ROBOT['map_loc'] + '.yaml')}, T]),
        *[Node(package=p, executable=e, name=e, parameters=[P, T],
               remappings=([('cmd_vel', '/cmd_vel_raw')] if (real and e == 'controller_server') else [])) for p, e in nav],
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager',
             parameters=[T, {'autostart': True, 'bond_timeout': 0.0,
                             'node_names': ['map_server'] + extra + [e for _, e in nav] + (['collision_monitor'] if real else [])}]),
    ]
    if extra:
        nodes += [Node(package='nav2_map_server', executable='map_server', name='map_nav_server',
                       parameters=[{'yaml_filename': os.path.join(mdir, ROBOT['map_nav'] + '.yaml'), 'topic_name': 'map_nav'}, T]),
                  Node(package='vla_rag_nav', executable='scan_filter', parameters=[T])]
    if real:
        nodes.append(Node(package='nav2_collision_monitor', executable='collision_monitor', name='collision_monitor', parameters=[P, T]))
    if rviz:
        nodes.append(Node(package='rviz2', executable='rviz2', parameters=[T], arguments=[
            '-d', os.path.join(get_package_share_directory('nav2_bringup'), 'rviz', 'nav2_default_view.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('engine', default_value='ogre2', description='ogre2 (GPU) ou ogre (CPU, Ogre 1.x)'),
        DeclareLaunchArgument('gui', default_value='false'), DeclareLaunchArgument('profile', default_value='v2', description='v2, real ou real_re (real com ré, só simulação)'), DeclareLaunchArgument('world', default_value=''), DeclareLaunchArgument('maps', default_value=''), DeclareLaunchArgument('rviz', default_value='false'), DeclareLaunchArgument('camera', default_value='true', description='false remove a câmera RGB-D (ensaios só de navegação)'),
        OpaqueFunction(function=setup)])
