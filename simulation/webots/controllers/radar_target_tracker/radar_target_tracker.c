/*
 * ROADWISE - Webots Radar Communication Bridge
 * Preserves radar visualization and transmits detections
 * to the ROADWISE Python vehicle controller.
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
#define MAX_TARGETS 64
#define MAX_RAW_TARGETS 256
#define RENDERING_DEVICE_NUMBER 5

const char *rendering_devices_name[RENDERING_DEVICE_NUMBER] = {
    "FRONT_RIGHT_LIDAR",
    "FRONT_LEFT_LIDAR",
    "REAR_RIGHT_LIDAR",
    "REAR_LEFT_LIDAR",
    "TOP_CAMERA"
};

/* One radar detection. */
typedef struct {
    float distance;
    float azimuth;
    float radial_speed;
    float received_power;
} RadarDetection;

/* Fixed-size packet shared with the Python controller (4 + 64*16 = 1028 B). */
typedef struct {
    uint32_t count;
    RadarDetection detections[MAX_TARGETS];
} RadarPacket;

/*
 * Simulation-evaluation-only SUMO ground-truth metadata packet (channel 1).
 * Radar detections alone cannot reliably classify vehicles; this separate
 * channel is strictly for mixed-traffic simulation evaluation.
 */
#pragma pack(push, 1)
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
    SumoMetadataRecord records[MAX_TARGETS];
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

static void classify_webots_vehicle(
    WbNodeRef node,
    uint8_t *out_class,
    float *out_len,
    float *out_wid
) {
    *out_class = 1; /* default car */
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
            *out_class = 5; /* trailer */
            *out_len = 14.0f;
            *out_wid = 2.5f;
        } else {
            *out_class = 4; /* truck */
            *out_len = 8.0f;
            *out_wid = 2.4f;
        }
    } else if (
        strcmp(type_name, "MotorbikeSimple") == 0 ||
        strcmp(type_name, "ScooterSimple") == 0
    ) {
        *out_class = 2; /* motorcycle */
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
            if (dist_sq > 150.0 * 150.0)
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

    int emit_count = candidate_count < MAX_TARGETS ? candidate_count : MAX_TARGETS;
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


static int compare_detections_by_distance(const void *a, const void *b) {
    const RadarDetection *da = (const RadarDetection *)a;
    const RadarDetection *db = (const RadarDetection *)b;
    if (da->distance < db->distance)
        return -1;
    if (da->distance > db->distance)
        return 1;
    return 0;
}


/* Hide a visualization object when it is not being used. */
static void hide_target(WbFieldRef translation_field) {
    if (translation_field == NULL)
        return;

    const double hidden_position[3] = {0.0, 0.0, -10.0};

    wb_supervisor_field_set_sf_vec3f(
        translation_field,
        hidden_position
    );
}


int main(int argc, char **argv) {

    wb_robot_init();

    /* Initialize radar. */
    WbDeviceTag radar = wb_robot_get_device("radar");

    if (radar == 0) {
        printf("ERROR: Radar device not found.\n");
        wb_robot_cleanup();
        return 1;
    }

    wb_radar_enable(radar, TIME_STEP);

    /* Initialize emitter. */
    WbDeviceTag emitter =
        wb_robot_get_device("roadwise_emitter");

    if (emitter == 0) {
        printf("ERROR: roadwise_emitter not found.\n");
        wb_robot_cleanup();
        return 1;
    }

    printf("ROADWISE radar communication bridge started.\n");


    /*
     * Initialize original radar visualization.
     */

    WbFieldRef translation_fields[MAX_TARGETS] = {NULL};
    WbFieldRef color_fields[MAX_TARGETS] = {NULL};
    WbFieldRef size_fields[MAX_TARGETS] = {NULL};

    WbNodeRef self_node = wb_supervisor_node_get_self();

    if (self_node == NULL) {
        printf("ERROR: Supervisor node not found.\n");
        wb_robot_cleanup();
        return 1;
    }

    WbFieldRef children_field =
        wb_supervisor_node_get_field(self_node, "children");

    if (children_field == NULL) {
        printf("ERROR: Supervisor children field not found.\n");
        wb_robot_cleanup();
        return 1;
    }

    const char *target_string =
        "Pose {\n"
        "  translation 0 0 -10.0\n"
        "  children [\n"
        "    Shape {\n"
        "      appearance Appearance {\n"
        "        material Material {\n"
        "          diffuseColor 0.8 0 0.0117647\n"
        "          transparency 0.7\n"
        "        }\n"
        "      }\n"
        "      geometry Box {\n"
        "        size 5.0 2.5 2.0\n"
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n";


    /* Create visualization objects. */
    for (int i = 0; i < MAX_TARGETS; i++) {

        wb_supervisor_field_import_mf_node_from_string(
            children_field,
            -1,
            target_string
        );

        WbNodeRef node =
            wb_supervisor_field_get_mf_node(
                children_field,
                -1
            );

        if (node == NULL) {
            printf("WARNING: Could not create visualization object %d.\n", i);
            continue;
        }

        translation_fields[i] =
            wb_supervisor_node_get_field(node, "translation");

        WbFieldRef node_children =
            wb_supervisor_node_get_field(node, "children");

        WbNodeRef shape_node =
            wb_supervisor_field_get_mf_node(node_children, 0);

        if (shape_node == NULL)
            continue;

        WbNodeRef appearance_node =
            wb_supervisor_field_get_sf_node(
                wb_supervisor_node_get_field(
                    shape_node,
                    "appearance"
                )
            );

        if (appearance_node == NULL)
            continue;

        WbNodeRef material_node =
            wb_supervisor_field_get_sf_node(
                wb_supervisor_node_get_field(
                    appearance_node,
                    "material"
                )
            );

        if (material_node == NULL)
            continue;

        color_fields[i] =
            wb_supervisor_node_get_field(
                material_node,
                "diffuseColor"
            );

        WbNodeRef box_node =
            wb_supervisor_field_get_sf_node(
                wb_supervisor_node_get_field(
                    shape_node,
                    "geometry"
                )
            );

        if (box_node != NULL) {
            size_fields[i] =
                wb_supervisor_node_get_field(
                    box_node,
                    "size"
                );
        }

        /* Preserve original visibility behavior. */
        for (int j = 0; j < RENDERING_DEVICE_NUMBER; j++) {

            WbNodeRef rendering_node =
                wb_supervisor_node_get_from_def(
                    rendering_devices_name[j]
                );

            if (rendering_node != NULL) {
                wb_supervisor_node_set_visibility(
                    node,
                    rendering_node,
                    false
                );
            }
        }
    }


    printf("ROADWISE: Radar visualization initialized.\n");


    /*
     * Main simulation loop.
     */

    int step_counter = 0;

    while (wb_robot_step(TIME_STEP) != -1) {

        const WbRadarTarget *targets =
            wb_radar_get_targets(radar);

        int target_count =
            wb_radar_get_number_of_targets(radar);

        RadarPacket packet = {0};
        RadarDetection valid_targets[MAX_RAW_TARGETS];
        int valid_count = 0;

        /*
         * Collect all valid detections above zero metres so we can sort by
         * ascending distance and prioritize the closest MAX_TARGETS threats.
         */
        int scan_limit = target_count;
        if (scan_limit > MAX_RAW_TARGETS)
            scan_limit = MAX_RAW_TARGETS;
        if (scan_limit < 0)
            scan_limit = 0;

        if (targets != NULL) {
            for (int i = 0; i < scan_limit; i++) {
                double distance = targets[i].distance;
                double azimuth = targets[i].azimuth;
                double radial_speed = targets[i].speed;
                double received_power = targets[i].received_power;

                if (!isfinite(distance) ||
                    !isfinite(azimuth) ||
                    distance <= 0.0) {
                    continue;
                }

                /*
                 * Webots can report NaN radial speed.
                 * Use zero as a temporary fallback.
                 */
                if (!isfinite(radial_speed))
                    radial_speed = 0.0;

                if (!isfinite(received_power))
                    received_power = -100.0;

                RadarDetection *det = &valid_targets[valid_count++];
                det->distance = (float)distance;
                det->azimuth = (float)azimuth;
                det->radial_speed = (float)radial_speed;
                det->received_power = (float)received_power;
            }
        }

        if (valid_count > 1) {
            qsort(
                valid_targets,
                (size_t)valid_count,
                sizeof(RadarDetection),
                compare_detections_by_distance
            );
        }

        int transmit_count = valid_count < MAX_TARGETS ? valid_count : MAX_TARGETS;

        for (int i = 0; i < transmit_count; i++) {
            double distance = valid_targets[i].distance;
            double azimuth = valid_targets[i].azimuth;
            double received_power = valid_targets[i].received_power;

            /*
             * Update radar visualization.
             */
            double x = distance * cos(azimuth);
            double y = -distance * sin(azimuth);
            double translation[3] = {x, y, -0.5};

            if (translation_fields[i] != NULL) {
                wb_supervisor_field_set_sf_vec3f(
                    translation_fields[i],
                    translation
                );
            }

            double color_factor = (received_power + 60.0) / 50.0;
            color_factor = fmax(fmin(color_factor, 1.0), 0.0);
            color_factor = pow(color_factor, 0.33);
            double color[3] = {color_factor, 0.0, 1.0 - color_factor};

            if (color_fields[i] != NULL) {
                wb_supervisor_field_set_sf_color(
                    color_fields[i],
                    color
                );
            }

            double power = pow(10.0, received_power / 10.0) * 0.001 * pow(distance, 4.0);
            double size[3] = {5.0, 2.5, 2.0};
            if (power < 0.005) {
                size[0] = 3.0;
                size[1] = 1.0;
                size[2] = 2.0;
            }
            else if (power > 0.015) {
                size[0] = 10.0;
                size[1] = 3.5;
                size[2] = 6.0;
            }

            if (size_fields[i] != NULL) {
                wb_supervisor_field_set_sf_vec3f(
                    size_fields[i],
                    size
                );
            }

            packet.detections[packet.count++] = valid_targets[i];
        }

        /*
         * Hide unused visualization objects.
         */
        for (int i = transmit_count; i < MAX_TARGETS; i++) {
            hide_target(translation_fields[i]);
        }

        /*
         * Send fixed-size packet to Python.
         *
         * Packet size:
         * 4 bytes count + 64 * 16 bytes detections = 1028 bytes.
         */

        wb_emitter_send(
            emitter,
            &packet,
            sizeof(packet)
        );

        step_counter++;

        /* Emit simulation-evaluation SUMO class/dimensions at 10 Hz on channel 1. */
        if (step_counter % 10 == 0) {
            emit_sumo_metadata(emitter);
        }

        /*
         * Diagnostics.
         */

        if (step_counter % 100 == 0) {

            printf(
                "ROADWISE RADAR | Webots targets: %d | "
                "Transmitted detections: %u\n",
                target_count,
                packet.count
            );

            if (packet.count > 0) {

                printf(
                    "ROADWISE FIRST TARGET | Distance: %.2f m | "
                    "Azimuth: %.3f rad | Radial speed: %.3f m/s\n",
                    packet.detections[0].distance,
                    packet.detections[0].azimuth,
                    packet.detections[0].radial_speed
                );
            }
        }
    }

    wb_robot_cleanup();

    return 0;
}