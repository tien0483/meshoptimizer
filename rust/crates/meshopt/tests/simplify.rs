use meshopt::simplify::{
    simplify, simplify_points, simplify_prune, simplify_scale, simplify_sloppy,
    simplify_with_attributes, simplify_with_update, SimplifyOptions, VertexLock,
};
use meshopt::{AttributeView, Error, PositionView};

#[test]
fn test_simplify() {
    // 0
    // 1 2
    // 3 4 5
    let ib: [u32; 12] = [
        0, 2, 1, //
        1, 2, 3, //
        3, 2, 4, //
        2, 5, 4, //
    ];

    let vb: [[f32; 3]; 6] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];

    let expected: [u32; 3] = [0, 5, 3];

    let mut dst = [0u32; 12];
    let mut error = 0.0f32;
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        3,
        1e-2,
        SimplifyOptions::empty(),
        Some(&mut error),
    )
    .unwrap();
    assert_eq!(count, 3);
    assert!(error < 1e-4);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_stuck() {
    // tetrahedron can't be simplified due to collapse error restrictions
    let vb1: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let ib1: [u32; 12] = [0, 1, 2, 0, 2, 3, 0, 3, 1, 2, 1, 3];
    let mut dst1 = [0u32; 12];
    assert_eq!(
        simplify(
            &mut dst1,
            &ib1,
            PositionView::from_slice(&vb1),
            6,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        12
    );

    // 5-vertex strip can't be simplified due to topology restriction since middle triangle has flipped winding
    let vb2: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [1.5, 1.0, 0.0],
    ];
    let ib2: [u32; 9] = [0, 1, 3, 3, 1, 4, 1, 2, 4]; // ok
    let ib3: [u32; 9] = [0, 1, 3, 1, 3, 4, 1, 2, 4]; // flipped

    let mut dst2 = [0u32; 9];
    assert_eq!(
        simplify(
            &mut dst2,
            &ib2,
            PositionView::from_slice(&vb2),
            6,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        6
    );
    assert_eq!(
        simplify(
            &mut dst2,
            &ib3,
            PositionView::from_slice(&vb2),
            6,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        9
    );

    // 4-vertex quad with a locked corner can't be simplified due to border error-induced restriction
    let vb4: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let ib4: [u32; 6] = [0, 1, 3, 0, 3, 2];
    let mut dst4 = [0u32; 6];
    assert_eq!(
        simplify(
            &mut dst4,
            &ib4,
            PositionView::from_slice(&vb4),
            3,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        6
    );

    // 4-vertex quad with a locked corner can't be simplified due to border error-induced restriction
    let vb5: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let ib5: [u32; 6] = [0, 1, 4, 0, 3, 2];
    let mut dst5 = [0u32; 6];
    assert_eq!(
        simplify(
            &mut dst5,
            &ib5,
            PositionView::from_slice(&vb5),
            3,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        6
    );
}

#[test]
fn test_simplify_sloppy_stuck() {
    let vb: [[f32; 3]; 3] = [[0.0, 0.0, 0.0]; 3];
    let ib: [u32; 6] = [0, 1, 2, 0, 1, 2];
    let mut target: [u32; 0] = [];

    // simplifying down to 0 triangles results in 0 immediately
    assert_eq!(
        simplify_sloppy(
            &mut target,
            &ib[..3],
            PositionView::from_slice(&vb),
            None,
            0,
            0.0,
            None,
        )
        .unwrap(),
        0
    );

    // simplifying down to 2 triangles given that all triangles are degenerate results in 0 as well
    assert_eq!(
        simplify_sloppy(
            &mut target,
            &ib,
            PositionView::from_slice(&vb),
            None,
            6,
            0.0,
            None,
        )
        .unwrap(),
        0
    );
}

#[test]
fn test_simplify_sloppy_locks() {
    // 0
    // 1 2
    // 3 4 5
    let ib: [u32; 12] = [
        0, 2, 1, //
        1, 2, 3, //
        3, 2, 4, //
        2, 5, 4, //
    ];

    let vb: [[f32; 3]; 6] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];

    // lock spine
    let locks: [u8; 6] = [1, 0, 1, 0, 0, 1];
    let expected: [u32; 6] = [0, 2, 1, 1, 2, 5];

    let mut dst = [0u32; 12];
    let mut error = 0.0f32;
    let count = simplify_sloppy(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        Some(&locks),
        3,
        1.0,
        Some(&mut error),
    )
    .unwrap();
    assert_eq!(count, 6);
    assert_eq!(error, 0.0);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_points_stuck() {
    let vb: [[f32; 3]; 3] = [[0.0, 0.0, 0.0]; 3];
    let mut target: [u32; 0] = [];

    // simplifying down to 0 points results in 0 immediately
    assert_eq!(
        simplify_points(&mut target, PositionView::from_slice(&vb), None, 0.0, 0).unwrap(),
        0
    );
}

#[test]
fn test_simplify_points_with_colors() {
    let vb: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let colors: [[f32; 3]; 5] = [
        [1.0, 0.0, 0.0],
        [0.9, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let mut dst = [0u32; 4];
    let count = simplify_points(
        &mut dst,
        PositionView::from_slice(&vb),
        Some((bytemuck::cast_slice(&colors), 12)),
        0.5,
        4,
    )
    .unwrap();
    assert!(count > 0 && count <= 4);
    for &idx in &dst[..count] {
        assert!((idx as usize) < vb.len());
    }
}

#[test]
fn test_simplify_flip() {
    let vb: [[f32; 3]; 9] = [
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, -0.2, -0.2],
        [1.0, 0.2, -0.2],
        [1.0, -0.2, 0.2],
        [1.0, 0.2, 0.2],
        [1.0, 0.5, -0.5],
        [1.0, -1.0, 0.0],
    ];

    // the collapse we expect is 7 -> 0
    let ib: [u32; 30] = [
        7, 4, 3, //
        1, 2, 5, //
        7, 1, 6, //
        // gets removed
        7, 8, 0, //
        7, 6, 4, //
        8, 5, 2, //
        8, 7, 3, //
        8, 3, 5, //
        5, 6, 1, //
        // gets removed
        7, 0, 1, //
    ];

    let expected: [u32; 24] = [
        0, 4, 3, //
        1, 2, 5, //
        0, 1, 6, //
        0, 6, 4, //
        8, 5, 2, //
        8, 0, 3, //
        8, 3, 5, //
        5, 6, 1, //
    ];

    let mut dst = [0u32; 30];
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        3,
        1e-3,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 24);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_scale() {
    let vb: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ];
    assert_eq!(simplify_scale(PositionView::from_slice(&vb)).unwrap(), 3.0);
    assert_eq!(simplify_scale(PositionView::from_slice(&[])).unwrap(), 0.0);
}

#[test]
fn test_simplify_degenerate() {
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ];

    // 0 1 2
    // 3 5
    // 4
    let ib: [u32; 18] = [
        0, 1, 3, //
        3, 1, 5, //
        1, 2, 5, //
        3, 5, 4, //
        // these two degenerate triangles create a fake reverse edge
        1, 0, 1, //
        // which breaks border classification
        0, 3, 0, //
    ];

    let expected: [u32; 6] = [0, 1, 4, 4, 1, 2];

    let mut dst = [0u32; 18];
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        3,
        1e-3,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 6);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_lock_border() {
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
    ];

    // 0 1 2
    // 3 4 5
    // 6 7 8
    let ib: [u32; 24] = [
        0, 1, 3, //
        3, 1, 4, //
        1, 2, 4, //
        4, 2, 5, //
        3, 4, 6, //
        6, 4, 7, //
        4, 5, 7, //
        7, 5, 8, //
    ];

    let expected: [u32; 18] = [
        0, 1, 3, //
        1, 2, 3, //
        3, 2, 5, //
        6, 3, 7, //
        3, 5, 7, //
        7, 5, 8, //
    ];

    let mut dst = [0u32; 24];
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        3,
        1e-3,
        SimplifyOptions::LOCK_BORDER,
        None,
    )
    .unwrap();
    assert_eq!(count, 18);
    assert_eq!(&dst[..count], &expected);
}

fn run_simplify_attr(skip_g: bool) {
    let mut vb = [[0.0f32; 6]; 8 * 3];

    for y in 0..8 {
        // first four rows are a blue gradient, next four rows are a yellow gradient
        let r = if y < 4 { 0.8 + y as f32 * 0.05 } else { 0.0 };
        let g = if y < 4 { 0.8 + y as f32 * 0.05 } else { 0.0 };
        let b = if y < 4 {
            0.0
        } else {
            0.8 + (7 - y) as f32 * 0.05
        };

        for x in 0..3 {
            let extra = if x == 2 && y == 7 { 0.03 } else { 0.0 };
            vb[y * 3 + x][0] = x as f32;
            vb[y * 3 + x][1] = y as f32;
            vb[y * 3 + x][2] = 0.03 * x as f32 + 0.03 * (y % 2) as f32 + extra;
            vb[y * 3 + x][3] = r;
            vb[y * 3 + x][4] = g;
            vb[y * 3 + x][5] = b;
        }
    }

    let mut ib = [0u32; 7 * 2 * 6];
    for y in 0..7 {
        for x in 0..2 {
            let base = (y * 2 + x) * 6;
            ib[base] = (y * 3 + x) as u32;
            ib[base + 1] = (y * 3 + x + 1) as u32;
            ib[base + 2] = ((y + 1) * 3 + x) as u32;
            ib[base + 3] = ((y + 1) * 3 + x) as u32;
            ib[base + 4] = (y * 3 + x + 1) as u32;
            ib[base + 5] = ((y + 1) * 3 + x + 1) as u32;
        }
    }

    let attr_weights = [0.5f32, if skip_g { 0.0 } else { 0.5 }, 0.5];

    let expected: [u32; 18] = [
        0, 2, 11, 0, 11, 9, //
        9, 11, 12, 12, 11, 14, //
        12, 14, 23, 12, 23, 21, //
    ];

    let vb_bytes: &[u8] = bytemuck::cast_slice(&vb);
    let pos_view = PositionView::from_bytes(vb_bytes, 24, 24).unwrap();
    let attr_view = AttributeView::from_bytes(&vb_bytes[12..], 24, 24, 3).unwrap();

    let mut dst = [0u32; 7 * 2 * 6];
    let count = simplify_with_attributes(
        &mut dst,
        &ib,
        pos_view,
        Some(attr_view),
        &attr_weights,
        None,
        6 * 3,
        1e-2,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 18);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_attr_false() {
    run_simplify_attr(false);
}

#[test]
fn test_simplify_attr_true() {
    run_simplify_attr(true);
}

#[test]
fn test_simplify_lock_flags() {
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
    ];

    let lock: [u8; 9] = [1, 1, 1, 1, 0, 1, 1, 1, 1];

    let ib: [u32; 24] = [
        0, 1, 3, //
        3, 1, 4, //
        1, 2, 4, //
        4, 2, 5, //
        3, 4, 6, //
        6, 4, 7, //
        4, 5, 7, //
        7, 5, 8, //
    ];

    let expected: [u32; 18] = [
        0, 1, 3, //
        1, 2, 3, //
        3, 2, 5, //
        6, 3, 7, //
        3, 5, 7, //
        7, 5, 8, //
    ];

    let mut dst = [0u32; 24];
    let count = simplify_with_attributes(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        None,
        &[],
        Some(&lock),
        3,
        1e-3,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 18);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_lock_flags_seam() {
    let vb: [[f32; 3]; 12] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
    ];

    let lock0: [u8; 12] = [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1];
    let lock1: [u8; 12] = [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1];
    let lock2: [u8; 12] = [1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1];
    let lock3: [u8; 12] = [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1];

    // 0 1-2 3
    // 4 5-6 7
    // 8 9-10 11
    let ib: [u32; 24] = [
        0, 1, 4, //
        4, 1, 5, //
        4, 5, 8, //
        8, 5, 9, //
        2, 3, 6, //
        6, 3, 7, //
        6, 7, 10, //
        10, 7, 11, //
    ];

    let mut res = [0u32; 24];
    let pos = PositionView::from_slice(&vb);

    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            None,
            &[],
            None,
            0,
            1.0,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        0
    );

    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            None,
            &[],
            Some(&lock0),
            0,
            1.0,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        12
    );

    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            None,
            &[],
            Some(&lock1),
            0,
            1.0,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        18
    );

    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            None,
            &[],
            Some(&lock2),
            0,
            1.0,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        24
    );

    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            None,
            &[],
            Some(&lock3),
            0,
            1.0,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        24
    );
}

#[test]
fn test_simplify_sparse() {
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 100.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 100.0],
        [1.0, 0.0, 0.1],
        [1.0, 1.0, 0.1],
        [1.0, 2.0, 0.1],
        [2.0, 0.0, 100.0],
        [2.0, 1.0, 0.0],
        [2.0, 2.0, 100.0],
    ];

    let vba: [f32; 9] = [100.0, 0.5, 100.0, 0.5, 0.5, 0.0, 100.0, 0.5, 100.0];
    let aw = [0.5f32];
    let lock: [u8; 9] = [8, 1, 8, 1, 0, 1, 8, 1, 8];

    //   1
    // 3 4 5
    //   7
    let ib: [u32; 12] = [3, 1, 4, 1, 5, 4, 3, 4, 7, 4, 5, 7];

    let mut res = [0u32; 12];
    let expected: [u32; 6] = [1, 5, 3, 3, 5, 7];

    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1e-3,
            SimplifyOptions::SPARSE,
            None,
        )
        .unwrap(),
        6
    );
    assert_eq!(&res[..6], &expected);

    let expecteda: [u32; 6] = [3, 1, 7, 1, 5, 7];
    let attr_view = AttributeView::from_bytes(bytemuck::cast_slice(&vba), 9, 4, 1).unwrap();
    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            Some(attr_view),
            &aw,
            Some(&lock),
            6,
            1e-1,
            SimplifyOptions::SPARSE,
            None,
        )
        .unwrap(),
        6
    );
    assert_eq!(&res[..6], &expecteda);

    // In-place update with SPARSE
    let mut ib_inplace = ib;
    let mut vb_inplace = vb;
    assert_eq!(
        simplify_with_update(
            &mut ib_inplace,
            bytemuck::cast_slice_mut(&mut vb_inplace),
            9,
            12,
            None,
            0,
            &[],
            0,
            None,
            6,
            1e-3,
            SimplifyOptions::SPARSE,
            None,
        )
        .unwrap(),
        6
    );
    assert_eq!(&ib_inplace[..6], &expected);

    // Review Focus #5: SPARSE vs SPARSE | ERROR_ABSOLUTE scaling
    // Full extent is 100.0; active subset extent is 2.0 (x in [0, 2], y in [0, 2], z in [0, 0.1]).
    assert_eq!(
        simplify_scale(PositionView::from_slice(&vb)).unwrap(),
        100.0
    );

    let mut err_sparse = 0.0f32;
    let mut err_dense = 0.0f32;
    let mut err_sparse_abs = 0.0f32;
    let mut err_dense_abs = 0.0f32;

    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1.0,
            SimplifyOptions::SPARSE,
            Some(&mut err_sparse),
        )
        .unwrap(),
        6
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1.0,
            SimplifyOptions::empty(),
            Some(&mut err_dense),
        )
        .unwrap(),
        6
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1.0,
            SimplifyOptions::SPARSE | SimplifyOptions::ERROR_ABSOLUTE,
            Some(&mut err_sparse_abs),
        )
        .unwrap(),
        6
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1.0,
            SimplifyOptions::ERROR_ABSOLUTE,
            Some(&mut err_dense_abs),
        )
        .unwrap(),
        6
    );

    // SPARSE relative error is normalized by subset extent (2.0), whereas non-SPARSE relative error is normalized by 100.0.
    // ERROR_ABSOLUTE returns matching absolute error with or without SPARSE (within float32 rescaling precision).
    assert!(err_sparse > 0.0);
    assert!((err_sparse_abs - err_dense_abs).abs() < 1e-5);
    assert!((err_sparse * 2.0 - err_sparse_abs).abs() < 1e-7);
    assert!((err_dense * 100.0 - err_dense_abs).abs() < 1e-7);

    // At target_error = 1e-4:
    // - empty() treats 1e-4 relative to full extent 100.0 (= 0.01 abs), so collapse succeeds (6).
    // - SPARSE treats 1e-4 relative to subset extent 2.0 (= 0.0002 abs < 0.000316 abs), so collapse stops (12).
    // - SPARSE | ERROR_ABSOLUTE and ERROR_ABSOLUTE both treat 1e-4 as absolute (< 0.000316), so both stop (12).
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1e-4,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        6
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1e-4,
            SimplifyOptions::SPARSE,
            None,
        )
        .unwrap(),
        12
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1e-4,
            SimplifyOptions::SPARSE | SimplifyOptions::ERROR_ABSOLUTE,
            None,
        )
        .unwrap(),
        12
    );
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            6,
            1e-4,
            SimplifyOptions::ERROR_ABSOLUTE,
            None,
        )
        .unwrap(),
        12
    );
}

#[test]
fn test_simplify_error_absolute() {
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
    ];

    let ib: [u32; 24] = [
        0, 1, 3, //
        3, 1, 4, //
        1, 2, 4, //
        4, 2, 5, //
        3, 4, 6, //
        6, 4, 7, //
        4, 5, 7, //
        7, 5, 8, //
    ];

    let mut dst = [0u32; 24];
    let mut error = 0.0f32;
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        18,
        2.0,
        SimplifyOptions::LOCK_BORDER | SimplifyOptions::ERROR_ABSOLUTE,
        Some(&mut error),
    )
    .unwrap();
    assert_eq!(count, 18);
    assert!((error - 0.85).abs() < 0.01);
}

#[test]
fn test_simplify_seam() {
    // xyz+attr
    let vb: [[f32; 4]; 16] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 2.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.3, 0.0],
        [1.0, 1.0, 0.3, 1.0],
        [1.0, 2.0, 0.0, 1.0],
        [2.0, 0.0, 0.0, 0.0],
        [2.0, 1.0, 0.1, 0.0],
        [2.0, 1.0, 0.1, 1.0],
        [2.0, 2.0, 0.0, 1.0],
        [3.0, 0.0, 0.0, 0.0],
        [3.0, 1.0, 0.0, 0.0],
        [3.0, 1.0, 0.0, 1.0],
        [3.0, 2.0, 0.0, 1.0],
    ];

    let ib: [u32; 36] = [
        0, 1, 4, //
        4, 1, 5, //
        2, 3, 6, //
        6, 3, 7, //
        4, 5, 8, //
        8, 5, 9, //
        6, 7, 10, //
        10, 7, 11, //
        8, 9, 12, //
        12, 9, 13, //
        10, 11, 14, //
        14, 11, 15, //
    ];

    let expected: [u32; 12] = [
        0, 1, 13, //
        2, 3, 14, //
        0, 13, 12, //
        14, 3, 15, //
    ];

    let vb_bytes: &[u8] = bytemuck::cast_slice(&vb);
    let pos = PositionView::from_bytes(vb_bytes, 16, 16).unwrap();
    let attr = AttributeView::from_bytes(&vb_bytes[12..], 16, 16, 1).unwrap();

    let mut res = [0u32; 36];
    let mut error = 0.0f32;

    assert_eq!(
        simplify(
            &mut res,
            &ib,
            pos,
            12,
            1.0,
            SimplifyOptions::empty(),
            Some(&mut error),
        )
        .unwrap(),
        12
    );
    assert_eq!(&res[..12], &expected);
    assert!((error - 0.1).abs() < 0.01);

    let aw = [1.0f32];
    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            Some(attr),
            &aw,
            None,
            12,
            2.0,
            SimplifyOptions::empty(),
            Some(&mut error),
        )
        .unwrap(),
        12
    );
    assert_eq!(&res[..12], &expected);
    assert!((error - 0.1).abs() < 0.01);
}

#[test]
fn test_simplify_seam_fake() {
    let vb: [[f32; 4]; 4] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 3.0],
    ];

    let ib: [u32; 6] = [0, 1, 2, 2, 1, 3];

    let vb_bytes: &[u8] = bytemuck::cast_slice(&vb);
    let pos = PositionView::from_bytes(vb_bytes, 4, 16).unwrap();
    let mut dst = [0u32; 6];
    assert_eq!(
        simplify(&mut dst, &ib, pos, 0, 1.0, SimplifyOptions::empty(), None).unwrap(),
        6
    );
}

#[test]
fn test_simplify_seam_attr() {
    let vb: [[f32; 4]; 12] = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 2.0, 0.0, 1.0],
        [4.0, 0.0, 0.0, 2.0],
        [4.0, 1.0, 0.0, 2.0],
        [4.0, 1.0, 0.0, 2.0],
        [4.0, 2.0, 0.0, 2.0],
    ];

    let ib: [u32; 24] = [
        0, 1, 4, //
        4, 1, 5, //
        2, 3, 6, //
        6, 3, 7, //
        4, 5, 8, //
        8, 5, 9, //
        6, 7, 10, //
        10, 7, 11, //
    ];

    let expected: [u32; 18] = [
        0, 1, 4, //
        2, 3, 7, //
        4, 1, 8, //
        8, 1, 9, //
        2, 7, 10, //
        10, 7, 11, //
    ];

    let vb_bytes: &[u8] = bytemuck::cast_slice(&vb);
    let pos = PositionView::from_bytes(vb_bytes, 12, 16).unwrap();
    let attr = AttributeView::from_bytes(&vb_bytes[12..], 12, 16, 1).unwrap();
    let aw = [1.0f32];

    let mut res = [0u32; 24];
    let mut error = 0.0f32;
    assert_eq!(
        simplify_with_attributes(
            &mut res,
            &ib,
            pos,
            Some(attr),
            &aw,
            None,
            12,
            2.0,
            SimplifyOptions::LOCK_BORDER,
            Some(&mut error),
        )
        .unwrap(),
        18
    );
    assert_eq!(&res[..18], &expected);
    assert!((error - 0.35).abs() < 0.01);
}

#[test]
fn test_simplify_debug() {
    let ib: [u32; 12] = [
        0, 2, 1, //
        1, 2, 3, //
        3, 2, 4, //
        2, 5, 4, //
    ];

    let vb: [[f32; 3]; 6] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];

    let expected: [u32; 3] = [9u32 << 28, 5 | (9u32 << 28), 3 | (9u32 << 28)];
    let internal_debug = SimplifyOptions::from_bits_retain(1 << 30);

    let mut dst = [0u32; 12];
    let mut error = 0.0f32;
    let count = simplify(
        &mut dst,
        &ib,
        PositionView::from_slice(&vb),
        3,
        1e-2,
        internal_debug,
        Some(&mut error),
    )
    .unwrap();
    assert_eq!(count, 3);
    assert!(error < 1e-4);
    assert_eq!(&dst[..count], &expected);
}

#[test]
fn test_simplify_prune() {
    let ib: [u32; 15] = [
        3, 2, 4, //
        0, 2, 1, //
        1, 2, 3, //
        2, 5, 4, //
        6, 7, 8, //
    ];

    let vb: [[f32; 3]; 9] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];

    let expected: [u32; 3] = [0, 5, 3];

    let mut dst = [0u32; 15];
    let mut error = 0.0f32;
    assert_eq!(
        simplify(
            &mut dst,
            &ib,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::PRUNE,
            Some(&mut error),
        )
        .unwrap(),
        3
    );
    assert!(error < 1e-4);
    assert_eq!(&dst[..3], &expected);

    let sub_ib = [dst[0], dst[1], dst[2]];
    let mut sub_dst = [0u32; 3];
    assert_eq!(
        simplify(
            &mut sub_dst,
            &sub_ib,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::PRUNE,
            Some(&mut error),
        )
        .unwrap(),
        3
    );
    assert_eq!(
        simplify(
            &mut sub_dst,
            &sub_ib,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::PRUNE | SimplifyOptions::SPARSE,
            Some(&mut error),
        )
        .unwrap(),
        3
    );
    assert_eq!(&sub_dst, &expected);
}

#[test]
fn test_simplify_prune_cleanup() {
    let ib: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 2.0, 1.0],
        [2.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 4.0, 2.0],
        [4.0, 0.0, 2.0],
    ];

    let expected: [u32; 3] = [6, 7, 8];

    let mut dst = [0u32; 9];
    let mut error = 0.0f32;
    assert_eq!(
        simplify(
            &mut dst,
            &ib,
            PositionView::from_slice(&vb),
            3,
            1.0,
            SimplifyOptions::LOCK_BORDER | SimplifyOptions::PRUNE,
            Some(&mut error),
        )
        .unwrap(),
        3
    );
    assert!((error - 0.37).abs() < 0.01);
    assert_eq!(&dst[..3], &expected);
}

#[test]
fn test_simplify_prune_func() {
    let ib: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 2.0, 1.0],
        [2.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 4.0, 2.0],
        [4.0, 0.0, 2.0],
    ];

    let expected: [u32; 3] = [6, 7, 8];

    let mut dst = [0u32; 9];
    assert_eq!(
        simplify_prune(&mut dst, &ib, PositionView::from_slice(&vb), 0.5).unwrap(),
        3
    );
    assert_eq!(&dst[..3], &expected);
}

#[test]
fn test_simplify_update() {
    let mut pos: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.9, 0.2, 0.1],
        [1.1, 0.2, 0.1],
    ];
    let mut attr: [f32; 5] = [0.0, 0.0, 0.0, 0.2, 0.1];

    //     1
    //    3 4
    // 0       2
    let mut ib: [u32; 15] = [0, 1, 3, 3, 1, 4, 4, 1, 2, 0, 3, 2, 3, 4, 2];
    let attr_weight = [1.0f32];

    let count = simplify_with_update(
        &mut ib,
        bytemuck::cast_slice_mut(&mut pos),
        5,
        12,
        Some(bytemuck::cast_slice_mut(&mut attr)),
        4,
        &attr_weight,
        1,
        None,
        9,
        1.0,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 9);

    let expected: [u32; 9] = [0, 1, 3, 3, 1, 2, 0, 3, 2];
    assert_eq!(&ib[..9], &expected);

    // border vertices haven't moved but may have small floating point drift
    for &a in &attr[..3] {
        assert!(a.abs() < 1e-6);
    }

    // center vertex got updated
    assert!((pos[3][0] - 0.88).abs() < 1e-2);
    assert!((pos[3][1] - 0.19).abs() < 1e-2);
    assert!((pos[3][2] - 0.11).abs() < 1e-2);
    assert!((attr[3] - 0.18).abs() < 1e-2);
}

fn run_simplify_update_locked(options: SimplifyOptions) {
    let mut pos: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.9, 0.2, 0.1],
        [1.1, 0.2, 0.1],
    ];
    let mut attr: [f32; 5] = [0.0, 0.0, 0.0, 0.2, 0.1];

    let mut ib: [u32; 15] = [0, 1, 3, 3, 1, 4, 4, 1, 2, 0, 3, 2, 3, 4, 2];
    let attr_weight = [1.0f32];
    let vertex_lock: [u8; 5] = [0, 0, 0, VertexLock::LOCK.bits(), 0];

    let count = simplify_with_update(
        &mut ib,
        bytemuck::cast_slice_mut(&mut pos),
        5,
        12,
        Some(bytemuck::cast_slice_mut(&mut attr)),
        4,
        &attr_weight,
        1,
        Some(&vertex_lock),
        9,
        1.0,
        options,
        None,
    )
    .unwrap();
    assert_eq!(count, 9);

    let expected: [u32; 9] = [0, 1, 3, 3, 1, 2, 0, 3, 2];
    assert_eq!(&ib[..9], &expected);

    for &a in &attr[..3] {
        assert!(a.abs() < 1e-6);
    }

    // locking guarantees exact result
    assert_eq!(pos[3][0], 0.9);
    assert_eq!(pos[3][1], 0.2);
    assert_eq!(pos[3][2], 0.1);
    assert_eq!(attr[3], 0.2);
}

#[test]
fn test_simplify_update_locked_default() {
    run_simplify_update_locked(SimplifyOptions::empty());
}

#[test]
fn test_simplify_update_locked_sparse() {
    run_simplify_update_locked(SimplifyOptions::SPARSE);
}

#[cfg(feature = "experimental")]
#[test]
fn test_simplify_folds() {
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
    ];

    // 0 1 2
    // 3 4 5 + flipped versions
    let ib: [u32; 24] = [
        0, 1, 3, 3, 1, 4, 1, 2, 4, 4, 2, 5, //
        0, 3, 1, 3, 4, 1, 1, 4, 2, 4, 5, 2, //
    ];

    let mut result = [0u32; 24];

    assert_eq!(
        simplify(
            &mut result,
            &ib,
            PositionView::from_slice(&vb),
            0,
            1e-3,
            SimplifyOptions::empty(),
            None,
        )
        .unwrap(),
        0
    );
    assert_eq!(
        simplify(
            &mut result,
            &ib,
            PositionView::from_slice(&vb),
            0,
            1e-3,
            SimplifyOptions::PRESERVE_FOLDS,
            None,
        )
        .unwrap(),
        12
    );

    let expected: [u32; 12] = [0, 2, 3, 3, 2, 5, 0, 3, 2, 3, 5, 2];
    assert_eq!(&result[..12], &expected);
}

#[test]
fn test_simplify_negative_zero_position_hashing() {
    // Vertices 1 and 2 have +0.0 vs -0.0 coordinates at the seam position [0.0, 1.0, 0.0],
    // and vertices 5 and 6 have +0.0 vs -0.0 at [1.0, 1.0, 0.0], etc.
    // With canonicalized -0.0 hashing, they weld identically to simplifySeam.
    let vb: [[f32; 3]; 16] = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-0.0, 1.0, -0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.3],
        [1.0, 1.0, 0.3],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.1],
        [2.0, 1.0, 0.1],
        [2.0, 2.0, 0.0],
        [3.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [3.0, 1.0, -0.0],
        [3.0, 2.0, 0.0],
    ];

    let ib: [u32; 36] = [
        0, 1, 4, //
        4, 1, 5, //
        2, 3, 6, //
        6, 3, 7, //
        4, 5, 8, //
        8, 5, 9, //
        6, 7, 10, //
        10, 7, 11, //
        8, 9, 12, //
        12, 9, 13, //
        10, 11, 14, //
        14, 11, 15, //
    ];

    let expected: [u32; 12] = [
        0, 1, 13, //
        2, 3, 14, //
        0, 13, 12, //
        14, 3, 15, //
    ];

    let mut res = [0u32; 36];
    let mut error = 0.0f32;
    assert_eq!(
        simplify(
            &mut res,
            &ib,
            PositionView::from_slice(&vb),
            12,
            1.0,
            SimplifyOptions::empty(),
            Some(&mut error),
        )
        .unwrap(),
        12
    );
    assert_eq!(&res[..12], &expected);
    assert!((error - 0.1).abs() < 0.01);

    // Also verify debug classification for welded -0.0 vertex (1 & 2 are Locked due to seam+border; 5 & 6 were Seam)
    let mut dbg_dst = [0u32; 36];
    let internal_debug = SimplifyOptions::from_bits_retain(1 << 30);
    let dbg_count = simplify(
        &mut dbg_dst,
        &ib,
        PositionView::from_slice(&vb),
        12,
        1.0,
        internal_debug,
        None,
    )
    .unwrap();
    assert_eq!(dbg_count, 12);
    // Vertex 1 and 2 are Kind_Locked (5), so bits 28..30 == 5; loop bit 31 is 0 (locked)
    assert_eq!((dbg_dst[1] >> 28) & 7, 5);
    assert_eq!((dbg_dst[3] >> 28) & 7, 5);
}

#[test]
fn test_simplify_u16_and_validation() {
    let vb: [[f32; 3]; 6] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];
    let ib16: [u16; 12] = [0, 2, 1, 1, 2, 3, 3, 2, 4, 2, 5, 4];
    let mut dst16 = [0u16; 12];
    let count = simplify(
        &mut dst16,
        &ib16,
        PositionView::from_slice(&vb),
        3,
        1e-2,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(count, 3);
    assert_eq!(&dst16[..3], &[0u16, 5, 3]);

    // Validation checks
    let mut small_dst = [0u16; 2];
    assert_eq!(
        simplify(
            &mut small_dst,
            &ib16,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::empty(),
            None,
        ),
        Err(Error::BufferTooSmall)
    );

    assert!(matches!(
        simplify(
            &mut dst16,
            &ib16[..11],
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::empty(),
            None,
        ),
        Err(Error::InvalidInput(_))
    ));

    assert!(matches!(
        simplify(
            &mut dst16,
            &ib16,
            PositionView::from_slice(&vb),
            3,
            -1.0,
            SimplifyOptions::empty(),
            None,
        ),
        Err(Error::InvalidInput(_))
    ));

    assert!(matches!(
        simplify(
            &mut dst16,
            &ib16,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::from_bits_retain(1 << 29),
            None,
        ),
        Err(Error::InvalidInput(_))
    ));

    // SIMPLIFY_INTERNAL_DEBUG with u16 must fail instead of silently truncating debug bits
    assert!(matches!(
        simplify(
            &mut dst16,
            &ib16,
            PositionView::from_slice(&vb),
            3,
            1e-2,
            SimplifyOptions::from_bits_retain(1 << 30),
            None,
        ),
        Err(Error::InvalidInput(_))
    ));

    // Destination is not mutated on Err, and tail beyond indices.len() is preserved for u16
    let mut oversized = [0xBEEFu16; 16];
    assert!(matches!(
        simplify(
            &mut oversized,
            &ib16,
            PositionView::from_slice(&vb),
            3,
            -1.0,
            SimplifyOptions::empty(),
            None,
        ),
        Err(Error::InvalidInput(_))
    ));
    assert!(oversized.iter().all(|&x| x == 0xBEEF));

    let ok_count = simplify(
        &mut oversized,
        &ib16,
        PositionView::from_slice(&vb),
        3,
        1e-2,
        SimplifyOptions::empty(),
        None,
    )
    .unwrap();
    assert_eq!(ok_count, 3);
    assert_eq!(&oversized[..3], &[0u16, 5, 3]);
    assert_eq!(&oversized[12..], &[0xBEEFu16; 4]);
}

#[test]
fn test_simplify_empty_and_sloppy_u16_overflow() {
    let mut empty_u32: [u32; 0] = [];
    let mut empty_u16: [u16; 0] = [];
    let mut empty_bytes: [u8; 0] = [];
    let empty_pos = PositionView::from_slice(&[]);
    let mut err = 42.0f32;

    assert_eq!(
        simplify(
            &mut empty_u32,
            &[],
            empty_pos,
            0,
            0.0,
            SimplifyOptions::empty(),
            Some(&mut err),
        )
        .unwrap(),
        0
    );
    assert_eq!(err, 0.0);

    assert_eq!(
        simplify_with_attributes(
            &mut empty_u16,
            &[],
            empty_pos,
            None,
            &[],
            None,
            0,
            0.0,
            SimplifyOptions::empty(),
            Some(&mut err),
        )
        .unwrap(),
        0
    );
    assert_eq!(
        simplify_with_update(
            &mut empty_u32,
            &mut empty_bytes,
            0,
            12,
            None,
            0,
            &[],
            0,
            None,
            0,
            0.0,
            SimplifyOptions::empty(),
            Some(&mut err),
        )
        .unwrap(),
        0
    );
    assert_eq!(
        simplify_sloppy(&mut empty_u32, &[], empty_pos, None, 0, 0.0, Some(&mut err)).unwrap(),
        0
    );
    assert_eq!(err, 1.0);
    assert_eq!(
        simplify_prune(&mut empty_u16, &[], empty_pos, 0.0).unwrap(),
        0
    );
    assert_eq!(
        simplify_points(&mut empty_u32, empty_pos, None, 0.0, 0).unwrap(),
        0
    );
    assert_eq!(simplify_scale(empty_pos).unwrap(), 0.0);

    // target_index_count == indices.len() fast path
    let vb = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let ib = [0u16, 1, 2];
    let mut dst16 = [0u16; 3];
    err = 123.0;
    assert_eq!(
        simplify(
            &mut dst16,
            &ib,
            PositionView::from_slice(&vb),
            3,
            0.01,
            SimplifyOptions::empty(),
            Some(&mut err),
        )
        .unwrap(),
        3
    );
    assert_eq!(dst16, ib);
    assert_eq!(err, 0.0);

    // simplify_sloppy::<u16> detects IndexOverflow when an unreferenced vertex >= 65536 wins a cell
    let mut big_vb = vec![[1.0f32, 1.0, 0.0]; 65_537];
    big_vb[0] = [0.0, 0.0, 0.05];
    big_vb[1] = [1.0, 0.0, 0.05];
    big_vb[2] = [0.0, 1.0, 0.05];
    big_vb[4] = [0.0, 0.0, -0.05];
    big_vb[5] = [1.0, 0.0, -0.05];
    big_vb[6] = [0.0, 1.0, -0.05];
    big_vb[65_536] = [0.0, 0.0, 0.0];
    let big_ib: [u16; 6] = [0, 1, 2, 4, 5, 6];
    let mut big_dst = [0u16; 6];
    assert_eq!(
        simplify_sloppy(
            &mut big_dst,
            &big_ib,
            PositionView::from_slice(&big_vb),
            None,
            6,
            0.2,
            None,
        ),
        Err(Error::IndexOverflow)
    );

    // simplify_sloppy with target_index_count == 0 still honors locks and target_error < 1.0
    let sloppy_ib: [u16; 12] = [0, 2, 1, 1, 2, 3, 3, 2, 4, 2, 5, 4];
    let sloppy_vb: [[f32; 3]; 6] = [
        [0.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ];
    let sloppy_locks: [u8; 6] = [1, 0, 1, 0, 0, 1];
    let mut sloppy_dst = [0xBEEFu16; 12];
    let mut sloppy_err = 9.0f32;
    let sloppy_count = simplify_sloppy(
        &mut sloppy_dst,
        &sloppy_ib,
        PositionView::from_slice(&sloppy_vb),
        Some(&sloppy_locks),
        0,
        1.0,
        Some(&mut sloppy_err),
    )
    .unwrap();
    assert_eq!(sloppy_count, 6);
    assert_eq!(sloppy_err, 0.0);
    assert_eq!(&sloppy_dst[..6], &[0u16, 2, 1, 1, 2, 5]);
    assert_eq!(&sloppy_dst[6..], &[0xBEEFu16; 6]);

    // simplify_sloppy BufferTooSmall leaves destination and result_error untouched
    let mut small_sloppy = [0xCAFEu16; 3];
    let mut untouched_err = 7.5f32;
    assert_eq!(
        simplify_sloppy(
            &mut small_sloppy,
            &sloppy_ib,
            PositionView::from_slice(&sloppy_vb),
            Some(&sloppy_locks),
            0,
            1.0,
            Some(&mut untouched_err),
        ),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(small_sloppy, [0xCAFEu16; 3]);
    assert_eq!(untouched_err, 7.5);

    // Zero-extent mesh with ERROR_ABSOLUTE | PRUNE and target_error == 0.0 exercises error_scale_sq == 0.0
    let zero_vb = [[1.0f32, 2.0, 3.0]; 3];
    let zero_ib = [0u32, 1, 2];
    let mut zero_dst = [0u32; 3];
    let mut zero_err = 1.0f32;
    assert_eq!(
        simplify(
            &mut zero_dst,
            &zero_ib,
            PositionView::from_slice(&zero_vb),
            0,
            0.0,
            SimplifyOptions::ERROR_ABSOLUTE | SimplifyOptions::PRUNE,
            Some(&mut zero_err),
        )
        .unwrap(),
        0
    );
    assert_eq!(zero_err, 0.0);

    // Power-of-two aligned sparse indices
    let mut pow2_vb = vec![[0.0f32, 0.0, 0.0]; 4097];
    pow2_vb[0] = [0.0, 4.0, 0.0];
    pow2_vb[512] = [0.0, 1.0, 0.0];
    pow2_vb[1024] = [2.0, 2.0, 0.0];
    pow2_vb[2048] = [0.0, 0.0, 0.0];
    pow2_vb[3072] = [1.0, 0.0, 0.0];
    pow2_vb[4096] = [4.0, 0.0, 0.0];
    let pow2_ib: [u32; 12] = [
        0, 1024, 512, //
        512, 1024, 2048, //
        2048, 1024, 3072, //
        1024, 4096, 3072, //
    ];
    let mut pow2_dst = [0u32; 12];
    let pow2_count = simplify(
        &mut pow2_dst,
        &pow2_ib,
        PositionView::from_slice(&pow2_vb),
        3,
        1e-2,
        SimplifyOptions::SPARSE,
        None,
    )
    .unwrap();
    assert_eq!(pow2_count, 3);
    assert_eq!(&pow2_dst[..3], &[0, 4096, 2048]);
}
