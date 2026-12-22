/*
 * ROADWISE P8 - Surround Multi-Radar Communication Bridge
 * Reads Front (100m), Rear (95m), Left BSM (45m), and Right BSM (45m) radars
 * on Channel 0 via RWP8 packet, plus eval-only SUMO RWM3 metadata on Channel 1.
 * Leaves P7 radar_target_tracker.c untouched.
 */

#include <webots/radar.h>
#include <webots/robot.h>
#include <webots/supervisor.h>
#include <webots/emitter.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define TIME_STEP 10
#define MAX_P8_TARGETS 96
#define MAX_RAW_PER_RADAR 128
#define MAX_RAW_TOTAL 512
#define MAX_META_TARGETS 64
#define RENDERING_DEVICE_NUMBER 5

#define SENSOR_FRONT 0u
#define SENSOR_REAR 1u
#define SENSOR_LEFT_BSM 2u
#define SENSOR_RIGHT_BSM 3u

const char *rendering_devices_name[RENDERING_DEVICE_NUMBER] = {
    "FRONT_RIGHT_LIDAR",
    "FRONT_LEFT_LIDAR",
    "REAR_RIGHT_LIDAR",
    "REAR_LEFT_LIDAR",
    "TOP_CAMERA"
};

#pragma pack(push, 1)
typedef struct {
    float distance;
    float azimuth;
    float radial_speed;
    float received_power;
    uint32_t sensor_id;
} P8RadarDetection;

/* 12 + 96 * 20 = 1932 bytes */
typedef struct {
    char magic[4];
    uint32_t count;
    uint32_t sensor_health_mask;
    P8RadarDetection detections[MAX_P8_TARGETS];
} P8RadarPacket;

typedef struct {
    float x;
    float y;
    float length;
    float width;
    uint8_t class_id;
    uint8_t reserved[3];
    char sumo_id[32];
} SumoMetadataRecord;

typedef struct {
    char magic[4];
    uint32_t count;
    SumoMetadataRecord records[MAX_META_TARGETS];
} SumoMetadataPacket;
#pragma pack(pop)

typedef struct {
    SumoMetadataRecord record;
    double dist_sq;
} SumoMetadataCandidate;

static int compare_meta_by_distance(const void *a, const void *b) {
    const SumoMetadataCandidate *ma = (const SumoMetadataCandidate *)a;
    const SumoMetadataCandidate *mb = (const SumoMetadataCandidate *)b;
    if (ma->dist_sq < mb->dist_sq)
        return -1;
    if (ma->dist_sq > mb->dist_sq)
        return 1;
    return 0;
}

static int compare_p8_by_distance(const void *a, const void *b) {
    const P8RadarDetection *da = (const P8RadarDetection *)a;
    const P8RadarDetection *db = (const P8RadarDetection *)b;
    if (da->distance < db->distance)
        return -1;
    if (da->distance > db->distance)
        return 1;
    return 0;
}

static void classify_webots_vehicle(
    WbNodeRef node,
    uint8_t *out_class,
    float *out_len,
    float *out_wid
) {
    *out_class = 1;
    *out_len = 4.8f;
    *out_wid = 1.9f;
    if (node == NULL)
        return;

    const char *type_name = wb_supervisor_node_get_type_name(node);
    WbNodeRef target = node;
    if (type_name != NULL && strcmp(type_name, "Solid") == 0) {
        WbFieldRef ch = wb_supervisor_node_get_field(node, "children");
        if (ch != NULL && wb_supervisor_field_get_count(ch) > 0) {
            WbNodeRef child = wb_supervisor_field_get_mf_node(ch, 0);
            if (child != NULL) {
                target = child;
                type_name = wb_supervisor_node_get_type_name(child);
            }
        }
    }
    if (type_name == NULL)
        return;

    if (strcmp(type_name, "BusSimple") == 0) {
        *out_class = 3;
        *out_len = 10.0f;
        *out_wid = 2.5f;
    } else if (strcmp(type_name, "TruckSimple") == 0) {
        WbFieldRef tr = wb_supervisor_node_get_field(target, "trailer");
        if (tr != NULL && wb_supervisor_field_get_sf_node(tr) != NULL) {
            *out_class = 5;
            *out_len = 14.0f;
            *out_wid = 2.5f;
        } else {
            *out_class = 4;
            *out_len = 8.0f;
            *out_wid = 2.4f;
        }
    } else if (
        strcmp(type_name, "MotorbikeSimple") == 0 ||
        strcmp(type_name, "ScooterSimple") == 0
    ) {
        *out_class = 2;
        *out_len = 2.8f;
        *out_wid = 0.9f;
    }
}

static void emit_sumo_metadata(WbDeviceTag emitter) {
    WbNodeRef root = wb_supervisor_node_get_root();
    if (root == NULL)
        return;
    WbFieldRef root_children = wb_supervisor_node_get_field(root, "children");
    if (root_children == NULL)
        return;

    WbNodeRef ego_node = wb_supervisor_node_get_from_def("WEBOTS_VEHICLE0");
    const double *ego_pos = ego_node != NULL ? wb_supervisor_node_get_position(ego_node) : NULL;

    SumoMetadataCandidate candidates[512];
    int candidate_count = 0;

    int n_children = wb_supervisor_field_get_count(root_children);
    for (int i = 0; i < n_children && candidate_count < 512; i++) {
        WbNodeRef node = wb_supervisor_field_get_mf_node(root_children, i);
        if (node == NULL)
            continue;
        const char *def_name = wb_supervisor_node_get_def(node);
        if (def_name == NULL)
            continue;
        int is_sumo = (strncmp(def_name, "SUMO_VEHICLE", 12) == 0);
        int is_static_veh = (strcmp(def_name, "WEBOTS_VEHICLE1") == 0);
        if (!is_sumo && !is_static_veh)
            continue;

        const double *pos = wb_supervisor_node_get_position(node);
        if (pos == NULL || !isfinite(pos[0]) || !isfinite(pos[1]) || fabs(pos[0]) > 5500.0)
            continue;

        double dist_sq = pos[0] * pos[0] + pos[1] * pos[1];
        if (ego_pos != NULL) {
            double dx = pos[0] - ego_pos[0];
            double dy = pos[1] - ego_pos[1];
            dist_sq = dx * dx + dy * dy;
            if (dist_sq > 180.0 * 180.0)
                continue;
        }

        uint8_t cls = 1;
        float length = 4.8f;
        float width = 1.9f;
        classify_webots_vehicle(node, &cls, &length, &width);

        double cx = pos[0];
        double cy = pos[1];
        if (is_sumo) {
            const double *rot = wb_supervisor_node_get_orientation(node);
            if (rot != NULL) {
                cx -= 0.5 * (double)length * rot[0];
                cy -= 0.5 * (double)length * rot[3];
            }
        }

        SumoMetadataCandidate *cand = &candidates[candidate_count++];
        memset(cand, 0, sizeof(*cand));
        cand->dist_sq = dist_sq;
        cand->record.x = (float)cx;
        cand->record.y = (float)cy;
        cand->record.length = length;
        cand->record.width = width;
        cand->record.class_id = cls;

        const char *resolved_id = def_name;
        WbFieldRef name_field = wb_supervisor_node_get_field(node, "name");
        if (name_field != NULL) {
            const char *node_name = wb_supervisor_field_get_sf_string(name_field);
            if (node_name != NULL && node_name[0] != '\0' && strncmp(node_name, "SUMO vehicle ", 13) != 0) {
                resolved_id = node_name;
            }
        }
        snprintf(cand->record.sumo_id, sizeof(cand->record.sumo_id), "%s", resolved_id);
    }

    if (candidate_count > 1) {
        qsort(candidates, (size_t)candidate_count, sizeof(SumoMetadataCandidate), compare_meta_by_distance);
    }

    SumoMetadataPacket meta = {0};
    meta.magic[0] = 'R';
    meta.magic[1] = 'W';
    meta.magic[2] = 'M';
    meta.magic[3] = '3';

    int emit_count = candidate_count < MAX_META_TARGETS ? candidate_count : MAX_META_TARGETS;
    meta.count = (uint32_t)emit_count;
    for (int i = 0; i < emit_count; i++) {
        meta.records[i] = candidates[i].record;
    }

    size_t payload_bytes =
        sizeof(meta.magic) + sizeof(meta.count) + meta.count * sizeof(SumoMetadataRecord);
    wb_emitter_set_channel(emitter, 1);
    wb_emitter_send(emitter, &meta, (int)payload_bytes);
    wb_emitter_set_channel(emitter, 0);
}

static void collect_radar_targets(
    WbDeviceTag dev,
    uint32_t sensor_id,
    double min_valid_range,
    P8RadarDetection *out_buf,
    int *in_out_count,
    int max_total
) {
    if (dev == 0 || wb_radar_get_sampling_period(dev) <= 0)
        return;
    const WbRadarTarget *targets = wb_radar_get_targets(dev);
    int n = wb_radar_get_number_of_targets(dev);
    if (targets == NULL || n <= 0)
        return;
    int scan_n = n < MAX_RAW_PER_RADAR ? n : MAX_RAW_PER_RADAR;
    for (int i = 0; i < scan_n && *in_out_count < max_total; i++) {
        double dist = targets[i].distance;
        double az = targets[i].azimuth;
        double spd = targets[i].speed;
        double pwr = targets[i].received_power;
        if (!isfinite(dist) || !isfinite(az) || dist < min_valid_range)
            continue;
        if (!isfinite(spd))
            spd = 0.0;
        if (!isfinite(pwr))
            pwr = -100.0;
        P8RadarDetection *d = &out_buf[(*in_out_count)++];
        d->distance = (float)dist;
        d->azimuth = (float)az;
        d->radial_speed = (float)spd;
        d->received_power = (float)pwr;
        d->sensor_id = sensor_id;
    }
}

int main(int argc, char **argv) {
    wb_robot_init();

    WbDeviceTag front_radar = wb_robot_get_device("radar");
    WbDeviceTag rear_radar = wb_robot_get_device("rear_radar");
    WbDeviceTag left_bsm = wb_robot_get_device("left_bsm_radar");
    WbDeviceTag right_bsm = wb_robot_get_device("right_bsm_radar");

    if (front_radar != 0)
        wb_radar_enable(front_radar, TIME_STEP);
    if (rear_radar != 0)
        wb_radar_enable(rear_radar, TIME_STEP);
    if (left_bsm != 0)
        wb_radar_enable(left_bsm, TIME_STEP);
    if (right_bsm != 0)
        wb_radar_enable(right_bsm, TIME_STEP);

    WbDeviceTag emitter = wb_robot_get_device("roadwise_emitter");
    if (emitter == 0) {
        printf("ERROR: P8 emitter roadwise_emitter not found.\n");
        wb_robot_cleanup();
        return 1;
    }
    wb_emitter_set_channel(emitter, 0);

    printf("ROADWISE P8: Surround radar bridge initialized (F=%d R=%d L=%d Rgt=%d).\n",
           front_radar != 0, rear_radar != 0, left_bsm != 0, right_bsm != 0);

    int step_counter = 0;
    while (wb_robot_step(TIME_STEP) != -1) {
        P8RadarDetection raw[MAX_RAW_TOTAL];
        int raw_count = 0;
        uint32_t mask = 0u;

        if (front_radar != 0 && wb_radar_get_sampling_period(front_radar) > 0) {
            mask |= (1u << SENSOR_FRONT);
            collect_radar_targets(front_radar, SENSOR_FRONT, 1.5, raw, &raw_count, MAX_RAW_TOTAL);
        }
        if (rear_radar != 0 && wb_radar_get_sampling_period(rear_radar) > 0) {
            mask |= (1u << SENSOR_REAR);
            collect_radar_targets(rear_radar, SENSOR_REAR, 1.5, raw, &raw_count, MAX_RAW_TOTAL);
        }
        if (left_bsm != 0 && wb_radar_get_sampling_period(left_bsm) > 0) {
            mask |= (1u << SENSOR_LEFT_BSM);
            collect_radar_targets(left_bsm, SENSOR_LEFT_BSM, 1.2, raw, &raw_count, MAX_RAW_TOTAL);
        }
        if (right_bsm != 0 && wb_radar_get_sampling_period(right_bsm) > 0) {
            mask |= (1u << SENSOR_RIGHT_BSM);
            collect_radar_targets(right_bsm, SENSOR_RIGHT_BSM, 1.2, raw, &raw_count, MAX_RAW_TOTAL);
        }

        if (raw_count > 1) {
            qsort(raw, (size_t)raw_count, sizeof(P8RadarDetection), compare_p8_by_distance);
        }

        P8RadarPacket pkt = {0};
        pkt.magic[0] = 'R';
        pkt.magic[1] = 'W';
        pkt.magic[2] = 'P';
        pkt.magic[3] = '8';
        pkt.sensor_health_mask = mask;
        int tx_n = raw_count < MAX_P8_TARGETS ? raw_count : MAX_P8_TARGETS;
        pkt.count = (uint32_t)tx_n;
        for (int i = 0; i < tx_n; i++) {
            pkt.detections[i] = raw[i];
        }

        wb_emitter_send(emitter, &pkt, sizeof(pkt));
        step_counter++;

        if (step_counter % 10 == 0) {
            emit_sumo_metadata(emitter);
        }
    }

    wb_robot_cleanup();
    return 0;
}
