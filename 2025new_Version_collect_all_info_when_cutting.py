#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import os
import csv
import cv2
import threading

from datetime import datetime
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import WrenchStamped
import message_filters
from MODBUS_client_cutting import MODBUS_control

import rtde.rtde as rtde
import rtde.rtde_config as rtde_config
import time




# ==========================
# 主数据采集类
# ==========================
class UR10eDataLogger:

    def __init__(self,
                 robot_ip,
                 output_csv,
                 image_dir,
                 record_rate=1.0,
                 config_file="record_configuration.xml"):

        self.robot_ip = robot_ip
        self.output_csv = output_csv
        self.image_dir = image_dir
        self.record_rate = record_rate
        self.config_file = config_file

        # ---- RTDE ----
        self.rtde_conn = None
        self.state = None

        # ---- ROS ----
        self.bridge = CvBridge()
        self.data_lock = threading.Lock()

        # ---- 缓存数据 ----
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_cam_stamp = None

        self.latest_ati_force = None
        self.latest_ati_torque = None
        self.ati_initial_force = None
        self.ati_initial_torque = None

        # ---- PLC ----
        self.plc_control = None

        # ---- 创建目录 ----
        os.makedirs(os.path.join(self.image_dir, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(self.image_dir, "depth"), exist_ok=True)

    # ==========================
    # RTDE 连接
    # ==========================
    def connect_rtde(self):
        config = rtde_config.ConfigFile(self.config_file)
        output_names, output_types = config.get_recipe("out")

        self.rtde_conn = rtde.RTDE(self.robot_ip, 30004)
        self.rtde_conn.connect()

        if not self.rtde_conn.send_output_setup(output_names, output_types):
            raise RuntimeError("RTDE output setup failed")

        if not self.rtde_conn.send_start():
            raise RuntimeError("RTDE start failed")

        rospy.loginfo("RTDE connected")

    # ==========================
    # CSV 初始化
    # ==========================
    def setup_csv(self):
        with open(self.output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp_ros",
                "q1","q2","q3","q4","q5","q6",
                "tcp_x", "tcp_y", "tcp_z","tcp_rx", "tcp_ry", "tcp_rz",
                "i1","i2","i3","i4","i5","i6",
                "fx","fy","fz",
                "tx","ty","tz",
                "end_effector_current"
            ])

        self.csv_file = open(self.output_csv, "a", newline="")
        self.csv_writer = csv.writer(self.csv_file)

    # ==========================
    # 相机 callback（只缓存）
    # ==========================
    def camera_callback(self, rgb_msg, depth_msg):
        with self.data_lock:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            self.latest_depth = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
            self.latest_cam_stamp = rgb_msg.header.stamp

    # ==========================
    # ATI callback（ROS time）
    # ==========================
    def ati_callback(self, msg):
        with self.data_lock:
            if self.ati_initial_force is None:
                self.ati_initial_force = [
                    msg.wrench.force.x,
                    msg.wrench.force.y,
                    msg.wrench.force.z
                ]
                self.ati_initial_torque = [
                    msg.wrench.torque.x,
                    msg.wrench.torque.y,
                    msg.wrench.torque.z
                ]
                rospy.loginfo("ATI offset initialized")

            self.latest_ati_force = [
                msg.wrench.force.x - self.ati_initial_force[0],
                msg.wrench.force.y - self.ati_initial_force[1],
                msg.wrench.force.z - self.ati_initial_force[2]
            ]
            self.latest_ati_torque = [
                msg.wrench.torque.x - self.ati_initial_torque[0],
                msg.wrench.torque.y - self.ati_initial_torque[1],
                msg.wrench.torque.z - self.ati_initial_torque[2]
            ]

    # ==========================
    # 主采样循环（唯一心跳）
    # ==========================
    def sampling_loop(self):
        rate = rospy.Rate(self.record_rate)

        while not rospy.is_shutdown():

            ros_ts = rospy.Time.now()

            # ---- RTDE 拉取 ----
            state = self.rtde_conn.receive()
            if not state:
                rate.sleep()
                continue

            with self.data_lock:
                if self.latest_rgb is None or self.latest_ati_force is None:
                    rate.sleep()
                    continue

                stamp_str = f"{ros_ts.to_sec():.9f}"

                # ---- 保存图像 ----
                cv2.imwrite(
                    os.path.join(self.image_dir, "rgb", stamp_str + ".png"),
                    self.latest_rgb
                )
                cv2.imwrite(
                    os.path.join(self.image_dir, "depth", stamp_str + ".png"),
                    self.latest_depth
                )

                # ---- PLC ----
                end_current = self.plc_control.read_cut_current()

                # ---- CSV ----
                row = [
                    ros_ts.to_sec(),
                    *state.actual_q,
                    *state.actual_TCP_pose, 
                    *state.actual_current,
                    *self.latest_ati_force,
                    *self.latest_ati_torque,
                    end_current
                ]
                self.csv_writer.writerow(row)

            rate.sleep()

    # ==========================
    # 主入口
    # ==========================
    def run(self, plc_control):

        self.plc_control = plc_control

        # ---- ROS Subscribers ----
        rgb_sub = message_filters.Subscriber(
            "/camera/color/image_raw", Image
        )
        depth_sub = message_filters.Subscriber(
            "/camera/aligned_depth_to_color/image_raw", Image
        )

        sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], 30, 0.2
        )
        sync.registerCallback(self.camera_callback)

        rospy.Subscriber(
            "/ft_wrench", WrenchStamped, self.ati_callback
        )

        self.setup_csv()
        self.connect_rtde()

        rospy.loginfo("UR10e multimodal logger started")
        self.sampling_loop()


# ==========================
# main
# ==========================
if __name__ == "__main__":

    rospy.init_node("ur10e_multimodal_logger")

    ROBOT_IP = "192.168.56.101"
    CSV_PATH = "/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/ur10e_with_info_data_log_20251216_2.csv"
    IMAGE_DIR = "/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/20251216_realsense_data2"
    
    # CSV_PATH = "/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/ur10e_with_info_data_log_202512164234523452.csv"
    # IMAGE_DIR = "/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir"
    CONFIG_FILE = "/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/record_configuration.xml"
    RECORD_RATE = 10.0  # Hz

    plc_control = MODBUS_control()
    
    logger = UR10eDataLogger(
        robot_ip=ROBOT_IP,
        output_csv=CSV_PATH,
        image_dir=IMAGE_DIR,
        record_rate=RECORD_RATE,
        config_file=CONFIG_FILE
)

    # 创建一个线程来运行 logger.run
    logger_thread = threading.Thread(target=logger.run, args=(plc_control,))
    logger_thread.daemon = True  # 设置为守护线程，程序退出时该线程会自动结束
    logger_thread.start()  # 启动线程

    plc_control.set_cut_start()
    rospy.sleep(1)
    plc_control.set_cut_out()
    while not rospy.is_shutdown():
        pass




    # rospy.sleep(3)
    # plc_control.set_cut_stop()

